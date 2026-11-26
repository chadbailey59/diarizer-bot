"""Stream a 16 kHz mono WAV through StreamingDiarizer in 20 ms packets and print segments."""

import sys
import time
import wave

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))
from diarizer import FRAME_SEC, StreamingDiarizer, load_model  # noqa: E402

THRESHOLD = 0.5


def main(path: str):
    with wave.open(path) as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1
        pcm = w.readframes(w.getnframes())
    load_model()
    d = StreamingDiarizer()
    probs, step_times = [], []
    packet = 320 * 2
    for i in range(0, len(pcm), packet):
        t = time.perf_counter()
        chunks = d.add_audio(pcm[i : i + packet])
        if chunks:
            step_times.append((time.perf_counter() - t) / len(chunks))
        probs.extend(c.probs for c in chunks)
    p = np.concatenate(probs)
    active = p > THRESHOLD
    label = np.where(active.any(1), p.argmax(1), -1)
    start = 0
    for f in range(1, len(label) + 1):
        if f == len(label) or label[f] != label[start]:
            if label[start] >= 0 and (f - start) * FRAME_SEC >= 0.3:
                print(f"{start * FRAME_SEC:6.2f}-{f * FRAME_SEC:6.2f}  speaker {label[start] + 1}")
            start = f
    print(f"steps={len(step_times)} mean={np.mean(step_times[2:]) * 1000:.1f} ms max={np.max(step_times[2:]) * 1000:.1f} ms")


if __name__ == "__main__":
    main(sys.argv[1])
