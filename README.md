# Diarizer bot

A listen-only Pipecat bot that labels live microphone audio as speech or
non-speech and attributes each 80 ms frame to one of up to 8 voices, numbered
in the order it first heard them. A web client shows the results in real time.

The model is NVIDIA [Nemotron 3
Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization), a
streaming Sortformer. Its speaker slots are sorted by arrival time, so
"Speaker 1" is always the first voice in the session.

Loading it needs RoPE support that isn't in a NeMo release yet (3.0.0 is the
newest on PyPI), so `server/pyproject.toml` pins NeMo to a commit on GitHub.
Move to a PyPI release once one includes it.

## Comparison view

The bot splits the input audio into two parallel branches, shown side by side:

- **Deepgram Nova-3** transcribes and diarizes on its own
  (`diarize_model=latest`).
- **Deepgram Flux + Nemotron**: Flux transcribes, and each Flux word gets the
  Nemotron speaker most active during that word. Flux ends turns on pauses,
  not speaker changes, so labeling whole turns would mix speakers.

Deepgram restarts timestamps at 0 on each new connection, and Pipecat drops
audio until a connection is up. `transcripts.py` records where each
connection starts on the session audio clock so Deepgram times line up with
the diarizer's frames.

`server/.env` needs `DEEPGRAM_API_KEY`. Each session uses two Deepgram
streams.

## Layout

- `server/diarizer.py`: per-session streaming wrapper around the model.
  Settings follow the model card's 0.32 s "ultra-low latency" row (3-frame
  chunks, 1-frame right context, 264-frame cache and FIFO). The model predicts
  every 10 ms; `output_subsampling_factor = 8` pools that to 80 ms frames.
- `server/transcripts.py`: the Nova and Flux branches, their timing offsets,
  and per-word speaker attribution for Flux. Sends `nova` and `flux` messages:
  `{type, final, segments: [{speaker, start, end, text}]}`.
- `server/bot.py`: Pipecat pipeline. Sends one RTVI `server-message` per
  240 ms chunk: `{type: "diarization", start_frame, frame_sec, probs}`, where
  `probs` holds three rows of eight speaker probabilities. Accepts a `reset`
  client request that starts a new speaker session.
- `client/`: Vite and TypeScript client using `@pipecat-ai/client-js` with the
  SmallWebRTC transport.

## Run

1. Start the bot on port 7880:

   ```bash
   cd server && uv run python bot.py --port 7880
   ```

2. Start the client on port 5180. Vite proxies `/api` to the bot:

   ```bash
   cd client && npm install && npm run dev
   ```

3. Open http://localhost:5180 and select **Connect mic**.

To check the UI without a mic or bot, open http://localhost:5180/?preview.

### Tailscale

Browsers only allow the microphone on HTTPS or `localhost`, so the client is
served on the tailnet through `tailscale serve`:

```bash
tailscale serve --bg --https=8880 http://127.0.0.1:5180
```

Open `https://<gpu-host>.<tailnet>.ts.net:8880`. To remove the proxy, run
`tailscale serve --https=8880 off`.

## Public deploy

Live demo: https://diarizer.chadbailey.net

A small web host serves the client publicly. The model still runs on the GPU
machine:

```
browser ──HTTPS──> Cloudflare tunnel ──> web host container (deploy/server.py)
                                              │ POST /start over the tailnet
                                              v
               GPU machine: tailscale serve :8881 ──> bot.py :7880
browser <──── Daily room (audio in, RTVI results out) ────> bot.py
```

- Public visitors can't open a direct WebRTC connection to the GPU machine, so the
  client uses the Daily transport on any host other than `localhost` or
  `*.ts.net`. Add `?transport=webrtc` or `?transport=daily` to override.
- `deploy/server.py` sends a fixed `/start` request (15-minute room, two
  participants) and allows 6 starts per IP every 10 minutes. It doesn't forward
  any other route.
- The bot accepts 3 concurrent sessions and ends each one after 10 minutes.
  Set `MAX_SESSIONS` and `MAX_SESSION_SECS` in `server/.env` to change that.
- `server/.env` holds `DAILY_API_KEY`.
- The GPU machine exposes the bot to the tailnet with
  `tailscale serve --bg --https=8881 http://127.0.0.1:7880`.

To deploy, copy `deploy/.env.example` to `deploy/.env`, fill in your hosts,
and run `deploy/deploy.sh`. It expects a web host with Docker, an external
`web` network shared with `cloudflared`, and a `~/.local/bin/server` helper
that manages Cloudflare DNS and tunnel rules; adapt those steps to your setup.
The public site works only while `bot.py` runs on the GPU machine.

## Test without a browser

```bash
cd server
scripts/make_test_audio.sh test_conversation.wav      # 3 espeak voices
uv run python scripts/diarize_file.py test_conversation.wav  # offline streaming
uv run python scripts/e2e_client.py test_conversation.wav    # SmallWebRTC, through the running bot
START_URL=https://diarizer.example.com/start \
  uv run python scripts/e2e_daily.py test_conversation.wav   # Daily, through the public site
```

Streaming output matches NeMo's offline `diarize()` on the same file (within
1e-5). Each 240 ms step takes about 13 ms on an RTX 5090. The espeak voices
are too similar for the model to tell apart; for a multi-speaker check, use
the 8-voice clip from the model repo:

```bash
curl -L -o voices.mp4 https://huggingface.co/nvidia/Nemotron-3-Diarization/resolve/main/nemotron3_tts_8_open_voices.mp4
ffmpeg -i voices.mp4 -vn -ac 1 -ar 16000 voices16k.wav
uv run python scripts/diarize_file.py voices16k.wav   # speakers 1-8 appear in order
```
