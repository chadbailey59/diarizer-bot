"""Headless Daily end-to-end test: POST /start, join the room with daily-python,
play a WAV as the mic, and print diarization turns from RTVI app messages."""

import json
import os
import sys
import threading
import time
import urllib.request
import uuid
import wave

from daily import CallClient, Daily, EventHandler

START_URL = os.environ.get("START_URL", "http://localhost:7880/start")


class Handler(EventHandler):
    def __init__(self):
        super().__init__()
        self.current, self.start, self.frames, self.events, self.transcripts = None, 0.0, 0, [], []

    def on_app_message(self, message, sender):
        if isinstance(message, str):
            message = json.loads(message)
        if message.get("label") != "rtvi-ai":
            return
        if message["type"] != "server-message":
            self.events.append(message["type"])
            return
        d = message["data"]
        if d.get("type") in ("nova", "flux"):
            if d.get("final"):
                self.transcripts.append(d)
            return
        if d.get("type") != "diarization":
            print("server-message:", d)
            return
        for k, p in enumerate(d["probs"]):
            t = (d["start_frame"] + k) * d["frame_sec"]
            spk = max(range(len(p)), key=p.__getitem__) if max(p) > 0.5 else None
            if spk != self.current:
                if self.current is not None and t - self.start >= 0.3:
                    print(f"{self.start:6.2f}-{t:6.2f}  speaker {self.current + 1}")
                self.current, self.start = spk, t
            self.frames += 1


def main(path: str, seconds: float):
    req = urllib.request.Request(START_URL, data=json.dumps({"transport": "daily"}).encode(),
                                 headers={"Content-Type": "application/json",
                                          "User-Agent": "Mozilla/5.0 (diarizer e2e test)"}, method="POST")
    info = json.loads(urllib.request.urlopen(req, timeout=30).read())
    print("room:", info["dailyRoom"].split("/")[-1])
    Daily.init()
    mic = Daily.create_microphone_device("mic", sample_rate=16000, channels=1, non_blocking=False)
    h = Handler()
    client = CallClient(event_handler=h)
    joined = threading.Event()
    client.join(info["dailyRoom"], info.get("dailyToken"), client_settings={
        "inputs": {"camera": False, "microphone": {"isEnabled": True, "settings": {"deviceId": "mic"}}}},
        completion=lambda data, err: joined.set())
    joined.wait(20)
    time.sleep(3)  # let the bot join
    client.send_app_message({"label": "rtvi-ai", "type": "client-ready", "id": str(uuid.uuid4()),
                             "data": {"version": "1.0.0", "about": {"library": "e2e-daily"}}})
    with wave.open(path) as w:
        pcm = w.readframes(w.getnframes())
    chunk = 16000 * 2 // 10  # 100 ms
    t0 = time.time()
    for i in range(0, len(pcm), chunk):
        if time.time() - t0 > seconds:
            break
        mic.write_frames(pcm[i:i + chunk])
    time.sleep(2)
    print(f"events={sorted(set(h.events))} received {h.frames} frames ({h.frames * 0.08:.1f}s)")
    for t in sorted(h.transcripts, key=lambda t: t["type"], reverse=True):
        for seg in t["segments"]:
            print(f"{t['type'].upper()} {seg['start']:6.2f}-{seg['end']:6.2f} spk {seg['speaker']}: {seg['text'][:60]}")
    client.leave()
    time.sleep(1)
    client.release()


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 60)
