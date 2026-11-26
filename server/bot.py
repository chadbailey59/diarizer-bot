"""Pipecat bot that compares live diarization approaches for an RTVI client.

The bot only listens. Input audio goes to two parallel branches:

- Nova: Deepgram Nova-3 transcribes and diarizes on its own (`nova` messages).
- Nemotron + Flux: the Nemotron diarizer sends `diarization` messages (three
  80 ms frames of per-speaker probabilities every 240 ms), and Deepgram Flux
  turns are attributed to Nemotron speakers (`flux` messages).

Speaker slots are ordered by arrival time in both diarizers, but the two
numberings are independent.
"""

import asyncio
import os

import numpy as np
from dotenv import load_dotenv
from loguru import logger

from pipecat.frames.frames import Frame, InputAudioRawFrame, StartFrame
from pipecat.pipeline.parallel_pipeline import ParallelPipeline
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.processors.frameworks.rtvi import RTVIServerMessageFrame
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.transports.base_transport import BaseTransport, TransportParams
from pipecat.transports.daily.transport import DailyParams

from diarizer import FRAME_SEC, SAMPLE_RATE, StreamingDiarizer, load_model
from transcripts import FluxReporter, NovaReporter, TimedFluxSTT, TimedNovaSTT

load_dotenv(override=True)

# Public sessions share the GPU and cost Daily minutes, so cap them.
MAX_SESSIONS = int(os.getenv("MAX_SESSIONS", "3"))
MAX_SESSION_SECS = int(os.getenv("MAX_SESSION_SECS", "600"))
_active_sessions = 0


class DiarizationProcessor(FrameProcessor):
    """Runs streaming Sortformer on input audio and pushes results to the client."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._queue: asyncio.Queue[bytes | None] = asyncio.Queue()
        self._diarizer: StreamingDiarizer | None = None
        self._worker = None
        # Probability history for attributing transcript turns. Frame f covers
        # session time base + f * FRAME_SEC, where base is the last reset point.
        self._history: list[np.ndarray] = []
        self._n_frames = 0
        self._samples = 0  # session audio processed, in samples
        self._base = 0.0

    def timebase(self) -> float:
        return self._base

    def covered_until(self) -> float:
        """Diarizer-relative time up to which probabilities exist."""
        return self._n_frames * FRAME_SEC

    def window(self, start: float, end: float) -> np.ndarray:
        """Probabilities for frames inside [start, end) in diarizer-relative seconds."""
        if not self._history:
            return np.zeros((0, 0))
        probs = np.concatenate(self._history)
        self._history = [probs]
        a = max(0, int(start / FRAME_SEC))
        b = min(len(probs), int(np.ceil(end / FRAME_SEC)))
        return probs[a:b]

    def reset(self):
        self._queue.put_nowait(None)

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, StartFrame) and self._worker is None:
            self._diarizer = await asyncio.to_thread(StreamingDiarizer)
            self._worker = self.create_task(self._run())
        elif isinstance(frame, InputAudioRawFrame):
            if frame.sample_rate != SAMPLE_RATE or frame.num_channels != 1:
                logger.warning(f"Unexpected audio format {frame.sample_rate} Hz x{frame.num_channels}")
            else:
                self._queue.put_nowait(frame.audio)
        await self.push_frame(frame, direction)

    async def cleanup(self):
        await super().cleanup()
        if self._worker:
            await self.cancel_task(self._worker)
            self._worker = None

    async def _run(self):
        while True:
            pcm = await self._queue.get()
            # Batch whatever has queued up so a slow step can catch up.
            parts = [pcm]
            while not self._queue.empty():
                parts.append(self._queue.get_nowait())
            if None in parts:
                cut = len(parts) - 1 - parts[::-1].index(None)
                self._samples += sum(len(p) // 2 for p in parts[:cut] if p is not None)
                logger.info("Resetting diarizer state")
                self._diarizer = await asyncio.to_thread(StreamingDiarizer)
                self._history, self._n_frames = [], 0
                self._base = self._samples / SAMPLE_RATE
                await self.push_frame(RTVIServerMessageFrame(data={"type": "reset"}))
                parts = parts[cut + 1 :]
                if not parts:
                    continue
            pcm = b"".join(parts)
            self._samples += len(pcm) // 2
            chunks = await asyncio.to_thread(self._diarizer.add_audio, pcm)
            for chunk in chunks:
                self._history.append(chunk.probs)
                self._n_frames += len(chunk.probs)
                await self.push_frame(
                    RTVIServerMessageFrame(
                        data={
                            "type": "diarization",
                            "start_frame": chunk.start_frame,
                            "frame_sec": FRAME_SEC,
                            "probs": np.round(chunk.probs, 3).tolist(),
                        }
                    )
                )


async def run_bot(transport: BaseTransport, runner_args: RunnerArguments, busy: bool = False):
    diarization = DiarizationProcessor()

    api_key = os.environ["DEEPGRAM_API_KEY"]
    nova = TimedNovaSTT(
        api_key=api_key,
        settings=TimedNovaSTT.Settings(
            model="nova-3",
            language="en",
            smart_format=True,
            interim_results=True,
            # Deepgram's newest diarization model. `diarize` must be left out:
            # Deepgram rejects it alongside `diarize_model` (even `diarize=false`).
            diarize=None,
            extra={"diarize_model": "latest"},
        ),
    )
    flux = TimedFluxSTT(api_key=api_key, settings=TimedFluxSTT.Settings(model="flux-general-en"))

    pipeline = Pipeline(
        [
            transport.input(),
            ParallelPipeline(
                [nova, NovaReporter(nova, diarization.timebase)],
                [diarization, flux, FluxReporter(flux, diarization)],
            ),
            transport.output(),
        ]
    )

    task = PipelineTask(
        pipeline,
        params=PipelineParams(audio_in_sample_rate=SAMPLE_RATE),
        idle_timeout_secs=runner_args.pipeline_idle_timeout_secs,
    )

    @task.rtvi.event_handler("on_client_message")
    async def on_client_message(rtvi, msg):
        if msg.type == "reset":
            diarization.reset()
            await rtvi.send_server_response(msg, {"ok": True})

    @task.rtvi.event_handler("on_client_ready")
    async def on_client_ready(rtvi):
        if busy:
            logger.warning(f"Rejecting session: {MAX_SESSIONS} sessions already active")
            await rtvi.send_server_message({"type": "busy", "max_sessions": MAX_SESSIONS})
            await asyncio.sleep(1)
            await task.cancel()
            return
        await rtvi.send_server_message({"type": "limits", "max_session_secs": MAX_SESSION_SECS})

        async def time_limit():
            await asyncio.sleep(MAX_SESSION_SECS)
            logger.info("Session reached its time limit")
            await rtvi.send_server_message({"type": "time-limit"})
            await asyncio.sleep(1)
            await task.cancel()

        limit_task = asyncio.create_task(time_limit())

        @task.event_handler("on_pipeline_finished")
        async def on_finished(task, frame):
            limit_task.cancel()

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        logger.info("Client connected")

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        logger.info("Client disconnected")
        await task.cancel()

    runner = PipelineRunner(handle_sigint=runner_args.handle_sigint)
    await runner.run(task)


async def bot(runner_args: RunnerArguments):
    global _active_sessions
    transport_params = {
        "webrtc": lambda: TransportParams(audio_in_enabled=True, audio_out_enabled=False),
        "daily": lambda: DailyParams(audio_in_enabled=True, audio_out_enabled=False),
    }
    busy = _active_sessions >= MAX_SESSIONS
    _active_sessions += 1
    logger.info(f"Session starting ({_active_sessions} active, limit {MAX_SESSIONS})")
    try:
        transport = await create_transport(runner_args, transport_params)
        await run_bot(transport, runner_args, busy=busy)
    finally:
        _active_sessions -= 1


if __name__ == "__main__":
    from pipecat.runner.run import main

    load_model()  # load once at startup so the first connection doesn't wait
    main()
