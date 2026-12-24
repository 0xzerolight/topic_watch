#!/usr/bin/env bash
# Run a built image the way an install does, and fail unless it serves.
# Usage: scripts/smoke_image.sh IMAGE
#
# CI runs this on every build, and docker-publish.yml before it pushes. The unit
# tests never start the image, so this is what covers the entrypoint, the
# bind-mounted volume and the installed `topic-watch` command.
set -euo pipefail

IMAGE="${1:?usage: smoke_image.sh IMAGE}"
NAME="topic-watch-smoke-$$"
# Neither the image default (1000) nor the CI user (1001) nor root, so the volume
# is only writable if the entrypoint applied PUID/PGID.
RUN_AS=1234

DATA_DIR="$(mktemp -d)"

finish() {
    local status=$?
    if [ "$status" != "0" ]; then
        echo "--- container log" >&2
        docker logs "$NAME" >&2 || true
    fi
    docker rm -f "$NAME" >/dev/null 2>&1 || true
    exit "$status"
}
trap finish EXIT

docker run -d --name "$NAME" -e PUID="$RUN_AS" -e PGID="$RUN_AS" \
    -v "$DATA_DIR:/app/data" -p 127.0.0.1::8000 "$IMAGE"

port="$(docker port "$NAME" 8000/tcp | head -n 1)"
port="${port##*:}"
healthy=0
for _ in $(seq 1 60); do
    if curl -sf --max-time 5 "http://localhost:${port}/health"; then
        healthy=1
        echo
        break
    fi
    sleep 1
done
if [ "$healthy" != "1" ]; then
    echo "/health did not answer within 60 seconds" >&2
    exit 1
fi

owner="$(docker exec "$NAME" stat -c %u /app/data/topic_watch.db)"
if [ "$owner" != "$RUN_AS" ]; then
    echo "the database belongs to uid $owner, expected $RUN_AS" >&2
    exit 1
fi

# The installed command, not `python -m app.cli`: only the former runs from
# site-packages, where it must still find the volume.
report="$(docker exec -u "$RUN_AS" "$NAME" topic-watch doctor)"
echo "$report"
if ! grep -qF "database: /app/data/topic_watch.db" <<< "$report"; then
    echo "topic-watch doctor does not read the database on the volume" >&2
    exit 1
fi
