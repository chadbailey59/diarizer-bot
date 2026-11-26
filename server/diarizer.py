"""Live speaker diarization with NVIDIA Nemotron 3 Diarization (streaming Sortformer).

The model outputs one speech probability per speaker slot (up to 8) for every
80 ms frame. Slots are ordered by arrival time: slot 0 is the first voice the
model heard, slot 1 the second, and so on. A frame where every slot is below
the threshold is non-speech.
"""

import threading
from dataclasses import dataclass

import numpy as np
import torch
from loguru import logger

MODEL_NAME = "nvidia/Nemotron-3-Diarization"
SAMPLE_RATE = 16000
HOP_SAMPLES = 160  # 10 ms mel-spectrogram hop
SUBSAMPLING = 8  # 8 mel frames per 80 ms diarization frame
FRAME_SEC = HOP_SAMPLES * SUBSAMPLING / SAMPLE_RATE

# Streaming settings from the model card's "ultra-low latency" (0.32 s) row.
# Other rows: 0.64 s uses chunk_len=6, chunk_right_context=2; 1.04 s uses 9 and 4.
STREAMING_CONFIG = {
    "chunk_len": 3,
    "chunk_right_context": 1,
    "chunk_left_context": 1,
    "fifo_len": 264,
    "spkcache_len": 264,
    "spkcache_update_period": 222,
}

# Extra mel frames computed on each side of a window so that STFT edge
# effects stay outside the frames the model sees.
EDGE_FRAMES = 4

_model = None
_model_lock = threading.Lock()


def load_model():
    """Load the model once per process and share it across sessions."""
    global _model
    with _model_lock:
        if _model is None:
            from nemo.collections.asr.models import SortformerEncLabelModel

            device = "cuda" if torch.cuda.is_available() else "cpu"
            logger.info(f"Loading {MODEL_NAME} on {device}")
            model = SortformerEncLabelModel.from_pretrained(MODEL_NAME, map_location=device)
            model.eval()
            modules = model.sortformer_modules
            for key, value in STREAMING_CONFIG.items():
                setattr(modules, key, value)
            # The model predicts every 10 ms; pool to 80 ms frames for the client.
            model.output_subsampling_factor = SUBSAMPLING
            model._check_streaming_parameters()
            model.streaming_mode = True
            model.async_streaming = False
            model.preprocessor.featurizer.dither = 0.0
            model.preprocessor.featurizer.pad_to = 0
            _model = model
        return _model


@dataclass
class DiarizationChunk:
    start_frame: int
    probs: np.ndarray  # shape (frames, n_speakers)


class StreamingDiarizer:
    """Per-session streaming state. Feed 16 kHz mono int16 PCM, get chunks back."""

    def __init__(self, model=None):
        self.model = model or load_model()
        modules = self.model.sortformer_modules
        self.n_spk = modules.n_spk
        self.chunk_feats = modules.chunk_len * SUBSAMPLING
        self.lc_feats = modules.chunk_left_context * SUBSAMPLING
        self.rc_feats = modules.chunk_right_context * SUBSAMPLING
        self.state = modules.init_streaming_state(batch_size=1, device=self.model.device)
        self.audio = np.zeros(0, dtype=np.float32)
        self.audio_offset = 0  # global sample index of self.audio[0]
        self.next_feat = 0  # global mel frame index where the next chunk starts
        self.next_frame = 0  # global diarization frame index of the next output

    def add_audio(self, pcm: bytes) -> list[DiarizationChunk]:
        samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        self.audio = np.concatenate([self.audio, samples])
        chunks = []
        while self._ready():
            chunks.append(self._step())
        return chunks

    def _total_samples(self) -> int:
        return self.audio_offset + len(self.audio)

    def _ready(self) -> bool:
        end_feat = self.next_feat + self.chunk_feats + self.rc_feats + EDGE_FRAMES
        return self._total_samples() >= end_feat * HOP_SAMPLES

    @torch.inference_mode()
    def _step(self) -> DiarizationChunk:
        stt = self.next_feat
        end = stt + self.chunk_feats
        left = min(self.lc_feats, stt)
        win_start_feat = max(0, stt - left - EDGE_FRAMES)
        win_end_feat = end + self.rc_feats + EDGE_FRAMES

        a = win_start_feat * HOP_SAMPLES - self.audio_offset
        b = win_end_feat * HOP_SAMPLES - self.audio_offset
        window = self.audio[a:b]

        signal = torch.from_numpy(window).unsqueeze(0).to(self.model.device)
        length = torch.tensor([signal.shape[1]], device=self.model.device)
        feats, _ = self.model.preprocessor(input_signal=signal, length=length)

        lo = stt - left - win_start_feat
        hi = end + self.rc_feats - win_start_feat
        chunk = feats[:, :, lo:hi].transpose(1, 2)
        chunk_len = torch.tensor([chunk.shape[1]], device=self.model.device)

        empty = torch.zeros((1, 0, self.n_spk), device=self.model.device)
        self.state, preds = self.model.forward_streaming_step(
            processed_signal=chunk,
            processed_signal_length=chunk_len,
            streaming_state=self.state,
            total_preds=empty,
            left_offset=left,
            right_offset=self.rc_feats,
        )

        out = DiarizationChunk(self.next_frame, preds[0].float().cpu().numpy())
        self.next_frame += out.probs.shape[0]
        self.next_feat = end

        # Drop audio the next window no longer needs.
        keep_from = max(0, (self.next_feat - self.lc_feats - EDGE_FRAMES) * HOP_SAMPLES)
        drop = keep_from - self.audio_offset
        if drop > 0:
            self.audio = self.audio[drop:]
            self.audio_offset = keep_from
        return out
