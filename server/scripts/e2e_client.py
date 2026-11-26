"""Headless end-to-end test: stream a WAV to the running bot over WebRTC and print diarization turns."""

import asyncio
import json
import os
import sys
import uuid

import aiohttp
from aiortc import RTCPeerConnection, RTCSessionDescription
from aiortc.contrib.media import MediaPlayer

URL = os.environ.get("OFFER_URL", "http://localhost:7880/api/offer")


async def main(path: str, seconds: float):
    pc = RTCPeerConnection()
    player = MediaPlayer(path)
    pc.addTrack(player.audio)
    pc.addTransceiver("video", direction="sendrecv")
    dc = pc.createDataChannel("chat")
    frames, current, start, transcripts = [], None, 0, []

    @dc.on("open")
    def on_open():
        dc.send(json.dumps({"label": "rtvi-ai", "type": "client-ready", "id": str(uuid.uuid4()),
                            "data": {"version": "1.0.0", "about": {"library": "e2e"}}}))

    @dc.on("message")
    def on_message(raw):
        nonlocal current, start
        msg = json.loads(raw)
        if msg.get("type") == "bot-ready":
            print("bot-ready")
        if msg.get("type") != "server-message":
            return
        if msg["data"].get("type") in ("nova", "flux"):
            if msg["data"].get("final"):
                transcripts.append(msg["data"])
            return
        if msg["data"].get("type") != "diarization":
            return
        d = msg["data"]
        for k, p in enumerate(d["probs"]):
            t = (d["start_frame"] + k) * d["frame_sec"]
            spk = max(range(len(p)), key=p.__getitem__) if max(p) > 0.5 else None
            if spk != current:
                if current is not None and t - start >= 0.3:
                    print(f"{start:6.2f}-{t:6.2f}  speaker {current + 1}")
                current, start = spk, t
            frames.append(p)

    await pc.setLocalDescription(await pc.createOffer())
    async with aiohttp.ClientSession() as s:
        async with s.post(URL, json={"sdp": pc.localDescription.sdp, "type": pc.localDescription.type}) as r:
            ans = await r.json()
    await pc.setRemoteDescription(RTCSessionDescription(sdp=ans["sdp"], type=ans["type"]))
    await asyncio.sleep(seconds)
    print(f"received {len(frames)} frames ({len(frames) * 0.08:.1f}s of audio)")
    for t in sorted(transcripts, key=lambda t: t["type"], reverse=True):
        if t["type"] == "nova":
            for seg in t["segments"]:
                print(f"NOVA {seg['start']:6.2f}-{seg['end']:6.2f} spk {seg['speaker']}: {seg['text'][:70]}")
        else:
            for seg in t["segments"]:
                print(f"FLUX {seg['start']:6.2f}-{seg['end']:6.2f} spk {seg['speaker']}: {seg['text'][:70]}")
    await pc.close()


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 42))
