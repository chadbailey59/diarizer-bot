"""Two transcript branches that run beside the Nemotron diarizer.

- Nova: Deepgram Nova-3 with Deepgram's own diarization (`diarize_model`).
- Flux: Deepgram Flux transcripts, with each word attributed to the Nemotron
  speaker active during it.

Every time sent to the client is in seconds of session audio, the same clock
the diarizer uses (measured from the last speaker reset).
"""

import asyncio
from typing import Any

import numpy as np
from loguru import logger

from pipecat.frames.frames import Frame, InterimTranscriptionFrame, TranscriptionFrame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.processors.frameworks.rtvi import RTVIServerMessageFrame
from pipecat.services.deepgram.flux.stt import DeepgramFluxSTTService
from pipecat.services.deepgram.stt import DeepgramSTTService

THRESHOLD = 0.5


class ConnectionClock:
    """Tracks where each Deepgram connection starts on the session audio clock.

    Pipecat's Deepgram services drop audio while their websocket is down, and
    Deepgram's timestamps restart at 0 on every new connection. Counting the
    audio handed to `run_stt` and noting the count when a new connection
    first receives audio gives the offset to add to Deepgram's timestamps.
    """

    def _init_clock(self):
        self._clock_samples = 0
        self._clock_conn = None
        self.connection_offset = 0.0

    def _current_connection(self) -> Any:
        raise NotImplementedError

    def _tick(self, audio: bytes):
        conn = self._current_connection()
        if conn is not None and conn is not self._clock_conn:
            self._clock_conn = conn
            self.connection_offset = self._clock_samples / self.sample_rate
            logger.info(f"{self}: new connection at {self.connection_offset:.2f}s of session audio")
        self._clock_samples += len(audio) // 2


class TimedNovaSTT(ConnectionClock, DeepgramSTTService):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._init_clock()

    def _current_connection(self):
        return self._connection

    async def run_stt(self, audio: bytes):
        self._tick(audio)
        async for frame in super().run_stt(audio):
            yield frame


class TimedFluxSTT(ConnectionClock, DeepgramFluxSTTService):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._init_clock()

    def _current_connection(self):
        return self._websocket if self._transport_is_active() else None

    async def run_stt(self, audio: bytes):
        self._tick(audio)
        async for frame in super().run_stt(audio):
            yield frame


class NovaReporter(FrameProcessor):
    """Turns Nova results into `nova` messages: runs of words by Deepgram speaker."""

    def __init__(self, stt: TimedNovaSTT, timebase, **kwargs):
        super().__init__(**kwargs)
        self._stt = stt
        self._timebase = timebase  # callable: session seconds at the last reset

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, (TranscriptionFrame, InterimTranscriptionFrame)) and frame.result is not None:
            msg = self._segments(frame.result, final=isinstance(frame, TranscriptionFrame))
            if msg:
                await self.push_frame(RTVIServerMessageFrame(data=msg))
            return  # consumed
        await self.push_frame(frame, direction)

    def _segments(self, result, final: bool) -> dict | None:
        try:
            words = result.channel.alternatives[0].words or []
        except (AttributeError, IndexError):
            return None
        shift = self._stt.connection_offset - self._timebase()
        segments: list[dict] = []
        for w in words:
            text = w.punctuated_word or w.word
            speaker = getattr(w, "speaker", None)
            start, end = w.start + shift, w.end + shift
            if end < 0:
                continue  # before the last speaker reset
            if segments and segments[-1]["speaker"] == speaker:
                segments[-1]["text"] += " " + text
                segments[-1]["end"] = round(end, 2)
            else:
                segments.append({"speaker": speaker, "start": round(max(0, start), 2), "end": round(end, 2), "text": text})
        if not segments:
            return None
        return {"type": "nova", "final": final, "segments": segments}


class FluxReporter(FrameProcessor):
    """Labels each Flux word with the Nemotron speaker active during it.

    Flux ends turns on pauses, not speaker changes, so one Flux turn can hold
    several speakers. Each word is assigned separately and consecutive words
    by the same speaker are grouped, giving `flux` messages shaped like Nova's.
    """

    # How long to wait for the diarizer to cover the end of a finished turn.
    MAX_WAIT_SECS = 1.5

    def __init__(self, stt: TimedFluxSTT, diarization, **kwargs):
        super().__init__(**kwargs)
        self._stt = stt
        self._diar = diarization
        self._last: dict | None = None  # latest TurnInfo of the open turn

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, (InterimTranscriptionFrame, TranscriptionFrame)):
            final = isinstance(frame, TranscriptionFrame)
            data = frame.result if isinstance(frame.result, dict) else None
            if data is None:
                # A turn cut short by a dropped connection carries no TurnInfo;
                # reuse the last one seen for that turn.
                data = self._last
            self._last = None if final else data
            if data:
                shift = self._stt.connection_offset - self._diar.timebase()
                if final:
                    self.create_task(self._send_when_ready(data, shift))
                else:
                    await self._send(data, shift, final=False)
            return  # consumed
        await self.push_frame(frame, direction)

    async def _send_when_ready(self, data: dict, shift: float):
        end = (data.get("audio_window_end") or 0) + shift
        waited = 0.0
        while self._diar.covered_until() < end and waited < self.MAX_WAIT_SECS:
            await asyncio.sleep(0.05)
            waited += 0.05
        await self._send(data, shift, final=True)

    async def _send(self, data: dict, shift: float, final: bool):
        segments = self._segments(data.get("words") or [], shift)
        if not segments:
            return
        await self.push_frame(
            RTVIServerMessageFrame(
                data={"type": "flux", "final": final, "turn": data.get("turn_index"), "segments": segments}
            )
        )

    def _segments(self, words: list[dict], shift: float) -> list[dict]:
        covered = self._diar.covered_until()
        segments: list[dict] = []
        prev: int | None = None
        for w in words:
            start, end = w.get("start", 0) + shift, w.get("end", 0) + shift
            if end < 0:
                continue  # before the last speaker reset
            if start >= covered:
                speaker = None  # the diarizer hasn't reached this word yet
            else:
                speaker = word_speaker(self._diar.window(start, max(end, start + 0.08)))
                if speaker is None:
                    speaker = prev  # a short word between active frames
            prev = speaker if speaker is not None else prev
            text = w.get("word", "")
            if segments and segments[-1]["speaker"] == speaker:
                segments[-1]["text"] += " " + text
                segments[-1]["end"] = round(end, 2)
            else:
                segments.append({"speaker": speaker, "start": round(max(0, start), 2), "end": round(end, 2), "text": text})
        return segments


def word_speaker(probs: np.ndarray) -> int | None:
    """The speaker most active across a word's frames, or None if nobody is."""
    if probs.size == 0:
        return None
    counts = (probs > THRESHOLD).sum(axis=0)
    if counts.max() > 0:
        return int(counts.argmax())
    mean = probs.mean(axis=0)
    return int(mean.argmax()) if mean.max() > 0.3 else None
