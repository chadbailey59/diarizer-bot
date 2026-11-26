#!/usr/bin/env bash
# Build the client and deploy the public front end to the web host.
# The bot itself keeps running on the GPU machine; see README.md.
# Settings come from deploy/.env (copy .env.example).
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -f .env ]; then
  echo "deploy/.env is missing; copy deploy/.env.example and fill it in." >&2
  exit 1
fi
set -a; . ./.env; set +a
: "${GEMINI_HOST:?}" "${DOMAIN:?}" "${TUNNEL:?}" "${DEST:?}" "${BOT_START_URL:?}"

HOST="$GEMINI_HOST"
CONTAINER=diarizer
PORT=8080

remote() { ssh "$HOST" "~/.local/bin/server $*" 2>&1 | sed 's/\x1b\[[0-9;]*m//g'; }

echo "1/6 DNS"
if ! remote cf dns list | grep -q "^  $DOMAIN .*proxied"; then
  remote cf dns add "$DOMAIN" CNAME "$TUNNEL" true
fi

echo "2/6 Tunnel ingress"
if ! remote cf tunnel list | grep -q "^  $DOMAIN "; then
  remote cf tunnel add "$DOMAIN" "http://$CONTAINER:$PORT"
fi

echo "3/6 Build client"
(cd ../client && npm run build)
rm -rf dist && cp -r ../client/dist dist

echo "4/6 Ship files"
ssh "$HOST" "mkdir -p $DEST"
printf 'BOT_START_URL=%s\n' "$BOT_START_URL" > bot.env
rsync -az --delete --exclude .env Dockerfile docker-compose.yml server.py bot.env dist "$HOST:$DEST/"

echo "5/6 Start"
ssh "$HOST" "cd $DEST && docker compose up -d --build"

echo "6/6 Verify"
ip=""
for _ in 1 2 3 4 5 6; do
  ip=$(dig +short "$DOMAIN" @1.1.1.1 | grep -E '^[0-9]+\.' | head -1 || true)
  [ -n "$ip" ] && break
  sleep 3
done
code=000
for _ in 1 2 3 4 5 6 7 8 9 10; do  # the container takes a few seconds to come up
  code=$(curl -sS --resolve "$DOMAIN:443:$ip" -A "Mozilla/5.0" -o /dev/null -w '%{http_code}' "https://$DOMAIN/" || true)
  [ "$code" = 200 ] && break
  sleep 2
done
echo "https://$DOMAIN/ -> $code"
resolvectl flush-caches 2>/dev/null || true
