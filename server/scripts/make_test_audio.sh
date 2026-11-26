#!/usr/bin/env bash
# Build a 3-speaker test conversation with espeak-ng: A, B, A, C, B, silence between turns.
set -euo pipefail
out="${1:-test_conversation.wav}"
tmp="$(mktemp -d)"
say() { espeak-ng -v "$1" -p "$2" -s 150 -w "$tmp/$3.raw.wav" "$4"; ffmpeg -loglevel error -y -i "$tmp/$3.raw.wav" -ar 16000 -ac 1 "$tmp/$3.wav"; }
say en-us+m3 35 1 "Hello there. I think we should start the meeting now, everyone is here and we have a lot to cover today."
say en-gb+f4 70 2 "Sounds good to me. I prepared the slides about the quarterly numbers, they look pretty strong this time."
say en-us+m3 35 3 "Great. Before that, can we review the action items from last week? I want to make sure nothing slipped."
say en-us+f2 99 4 "Sorry I am late. The traffic was terrible. Did I miss anything important about the budget discussion?"
say en-gb+f4 70 5 "Not yet, we were just getting started. Let me share my screen and walk through the numbers."
ffmpeg -loglevel error -y -f lavfi -t 1.0 -i anullsrc=r=16000:cl=mono "$tmp/sil.wav"
list="$tmp/list.txt"; : > "$list"
for i in 1 2 3 4 5; do echo "file '$tmp/$i.wav'" >> "$list"; echo "file '$tmp/sil.wav'" >> "$list"; done
ffmpeg -loglevel error -y -f concat -safe 0 -i "$list" -c pcm_s16le "$out"
for i in 1 2 3 4 5; do printf "%s " "$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$tmp/$i.wav")"; done; echo
rm -rf "$tmp"
