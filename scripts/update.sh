#!/usr/bin/env bash
# Topic Watch updater
# Usage: curl -fsSL https://raw.githubusercontent.com/0xzerolight/topic_watch/main/scripts/update.sh | bash
set -euo pipefail

REPO="0xzerolight/topic_watch"
IMAGE_REPO="ghcr.io/${REPO}"
INSTALL_DIR="${TOPIC_WATCH_DIR:-$HOME/topic-watch}"
# This script changes directory, which would move a relative path.
case "$INSTALL_DIR" in /*) ;; *) INSTALL_DIR="$PWD/$INSTALL_DIR" ;; esac
ENV_FILE="$INSTALL_DIR/.env"

# --- Colors (degrade gracefully) ---
if [ -t 1 ]; then
    GREEN='\033[0;32m'
    YELLOW='\033[0;33m'
    RED='\033[0;31m'
    RESET='\033[0m'
else
    GREEN='' YELLOW='' RED='' RESET=''
fi

info()  { echo -e "${GREEN}[+]${RESET} $*"; }
warn()  { echo -e "${YELLOW}[!]${RESET} $*"; }
error() { echo -e "${RED}[x]${RESET} $*" >&2; }

# Upsert a KEY=value line into .env, owner-only on every write path (mirrors
# scripts/install.sh's helper — no shared shell module between the two).
upsert_env() {
    local key="$1"
    local value="$2"
    local file="$3"
    if [ ! -f "$file" ]; then
        (umask 077; echo "${key}=${value}" > "$file")
    elif grep -q "^${key}=" "$file"; then
        local tmp
        tmp="$(mktemp "${file}.XXXXXX")"
        # grep exits 1 when the key was the file's only line.
        { grep -v "^${key}=" "$file" || true; } > "$tmp"
        echo "${key}=${value}" >> "$tmp"
        mv "$tmp" "$file"
    else
        # A last line without a newline would take the new setting onto itself.
        if [ -n "$(tail -c 1 "$file")" ]; then echo >> "$file"; fi
        echo "${key}=${value}" >> "$file"
    fi
    chmod 600 "$file"
}

# Read a KEY's value out of .env, or print nothing if absent/missing. Quotes and
# an inline comment are Compose syntax, not part of the value.
read_env() {
    local key="$1"
    local file="$2"
    [ -f "$file" ] || return 0
    grep -m1 "^${key}=" "$file" 2>/dev/null | cut -d= -f2- | tr -d '\r' | sed -E \
        -e 's/^[[:space:]]*"([^"]*)".*$/\1/' -e t \
        -e "s/^[[:space:]]*'([^']*)'.*\$/\1/" -e t \
        -e 's/(^|[[:space:]]+)#.*$//' -e 's/^[[:space:]]+//' -e 's/[[:space:]]+$//' || true
}

# Print the digest reference of the image the current container was created from,
# or nothing if there is no container or its image was built locally.
running_image() {
    local container image
    container="$(docker compose ps -aq topic-watch 2>/dev/null | head -n 1)" || return 0
    [ -n "$container" ] || return 0
    image="$(docker inspect --format '{{.Image}}' "$container" 2>/dev/null)" || return 0
    docker image inspect --format '{{index .RepoDigests 0}}' "$image" 2>/dev/null || true
}

# Up to two minutes: the first start of a new version backs up and migrates the
# database before it answers.
wait_healthy() {
    info "Waiting for health check..."
    for _ in $(seq 1 120); do
        if curl -sf --noproxy '*' --max-time 5 "http://${PROBE_HOST}:${PORT}/health" >/dev/null 2>&1; then
            return 0
        fi
        sleep 1
    done
    return 1
}

# With boot autostart, systemd holds an attached `docker compose up` for this
# directory. Stopping the container behind its back makes the unit exit and run
# its `docker compose down`, which would remove whatever is started next, so the
# rollback stops and starts the unit instead.
unit_runs_this_install() {
    systemctl --user is-active --quiet topic-watch 2>/dev/null \
        && [ "$(systemctl --user show -p WorkingDirectory --value topic-watch 2>/dev/null)" = "$INSTALL_DIR" ]
}

# Put back the database as it was before this update. The app writes a backup
# before it migrates, so a backup newer than LAST_BACKUP is this update's, and the
# oldest of those predates every migration it ran. An older one is never used: no
# new backup means nothing was migrated, and the database is current as it stands.
# The replaced database is set aside, not deleted. Runs with the container stopped.
restore_backup() {
    local candidate backup="" db="data/topic_watch.db"
    # The glob below finds nothing in a directory it cannot read, which must not pass
    # for "no new backup".
    if [ -d data/backups ] && { [ ! -r data/backups ] || [ ! -x data/backups ]; }; then
        error "Cannot read ${INSTALL_DIR}/data/backups, so the database was not restored."
        return 1
    fi
    for candidate in data/backups/topic_watch.*.db; do
        if [ -f "$candidate" ] && [[ "$candidate" > "$LAST_BACKUP" ]]; then
            backup="$candidate"
            break
        fi
    done
    [ -n "$backup" ] || return 0
    [ -f "$db" ] || return 1
    # Copy first: if this is not permitted, nothing has been moved yet. Onto a fresh
    # path, because cp would write through a symlink left there.
    rm -f "$db.restore" || return 1
    cp -p "$backup" "$db.restore" || return 1
    rm -f "$db.failed-update" "$db.failed-update-wal" "$db.failed-update-shm"
    mv -f "$db" "$db.failed-update" || return 1
    if [ -f "$db-wal" ]; then mv -f "$db-wal" "$db.failed-update-wal" || return 1; fi
    if [ -f "$db-shm" ]; then mv -f "$db-shm" "$db.failed-update-shm" || return 1; fi
    mv -f "$db.restore" "$db" || return 1
    info "Restored the database from ${backup}"
    info "The database the failed update left is kept as ${db}.failed-update; delete it when you no longer need it."
}

# --- Validate install ---
if [ ! -f "$INSTALL_DIR/docker-compose.yml" ]; then
    error "Topic Watch not found at $INSTALL_DIR"
    echo "  Install first: curl -fsSL https://raw.githubusercontent.com/0xzerolight/topic_watch/main/scripts/install.sh | bash"
    exit 1
fi

cd "$INSTALL_DIR"
# Without any "." or "..", as install.sh wrote it into the systemd unit.
INSTALL_DIR="$PWD"

# AUG-060: derive the effective port from the persisted .env, the same
# source docker-compose.yml itself reads, not just the process environment —
# an install on a custom port otherwise gets probed on 8000 here regardless
# of what it actually published.
PORT="${TOPIC_WATCH_PORT:-$(read_env TOPIC_WATCH_PORT "$ENV_FILE")}"
PORT="${PORT:-8000}"
BIND_ADDR="${TOPIC_WATCH_BIND_ADDR:-$(read_env TOPIC_WATCH_BIND_ADDR "$ENV_FILE")}"
# Where /health answers from this machine: a port published on one LAN address does
# not answer on localhost.
case "$BIND_ADDR" in
    ""|0.0.0.0|127.0.0.1) PROBE_HOST="localhost" ;;
    *)                    PROBE_HOST="$BIND_ADDR" ;;
esac

# --- Show current version ---
# </dev/null, here and below: `docker compose exec` forwards its stdin, and under
# `curl … | bash` stdin is the rest of this script. Without it the script was
# swallowed at this line and the run ended, with exit code 0 and no update.
CURRENT=$(docker compose exec -T topic-watch python -c "from app import __version__; print(__version__)" </dev/null 2>/dev/null || echo "unknown")
info "Current version: ${CURRENT}"

# TW-AUD-032: capture the image in use before touching anything, so a failed
# update can restart on this exact known-good image rather than whatever
# "latest" now resolves to. The container is asked first: a compose file that
# hardcodes its image ignores .env, so the digest there may never have run.
PREV_IMAGE="$(running_image)"
PREV_IMAGE="${PREV_IMAGE:-$(read_env TOPIC_WATCH_IMAGE "$ENV_FILE")}"

# The newest backup before the update; restore_backup only uses later ones.
LAST_BACKUP=""
for backup_file in data/backups/topic_watch.*.db; do
    if [ -f "$backup_file" ]; then LAST_BACKUP="$backup_file"; fi
done

# --- Pull new image ---
# Pull the floating tag explicitly (shell env overrides .env for Compose
# interpolation): otherwise, once TOPIC_WATCH_IMAGE is pinned to a digest,
# `docker compose pull` would just re-fetch that same pinned digest forever
# and updates would never advance.
info "Pulling latest image..."
TOPIC_WATCH_IMAGE="${IMAGE_REPO}:latest" docker compose pull

# Compose files from before 1.5.0 name the image directly, which makes the digest
# in .env (and a rollback to it) a no-op. Only that line is rewritten: the rest of
# the file may carry the user's own edits. Done after the pull so that a failed
# pull leaves the install exactly as it was.
if grep -qE "^[[:space:]]*image:[[:space:]]*[\"']?${IMAGE_REPO}(:latest)?[\"']?[[:space:]]*\$" docker-compose.yml; then
    rewritten="$(mktemp docker-compose.yml.XXXXXX)"
    sed -E "s|^([[:space:]]*image:[[:space:]]*)[\"']?${IMAGE_REPO}(:latest)?[\"']?[[:space:]]*\$|\1\${TOPIC_WATCH_IMAGE:-${IMAGE_REPO}:latest}|" \
        docker-compose.yml > "$rewritten"
    # Written through, not moved, so the file keeps its owner and mode.
    cat "$rewritten" > docker-compose.yml
    rm -f "$rewritten"
    info "docker-compose.yml now takes its image from .env"
fi

# Any other image named there, such as a release tag, is the user's own choice: it
# stays, and it decides what runs, whatever this script pulled and pinned.
OWN_IMAGE="$(grep -E "^[[:space:]]*image:.*${IMAGE_REPO}" docker-compose.yml | grep -v TOPIC_WATCH_IMAGE | head -n 1 || true)"
if [ -n "$OWN_IMAGE" ]; then
    warn "docker-compose.yml names its image directly:"
    warn "  $(echo "$OWN_IMAGE" | sed -E 's/^[[:space:]]+//')"
    warn "That line decides which version runs, not this updater. To get updates, edit"
    warn "${INSTALL_DIR}/docker-compose.yml and change the line to:"
    warn "  image: \${TOPIC_WATCH_IMAGE:-${IMAGE_REPO}:latest}"
fi

# Re-pin .env to the digest just pulled, so the *next* restart (reboot,
# systemd) reruns this specific image instead of a movable "latest" tag.
NEW_DIGEST="$(docker inspect --format '{{index .RepoDigests 0}}' "${IMAGE_REPO}:latest" 2>/dev/null || true)"
HEALTHY=0
if [ -n "$NEW_DIGEST" ]; then
    upsert_env "TOPIC_WATCH_IMAGE" "$NEW_DIGEST" "$ENV_FILE"
    info "Restarting Topic Watch..."
    if docker compose up -d && wait_healthy; then HEALTHY=1; fi
else
    warn "Could not resolve a pinned digest for ${IMAGE_REPO}:latest; running unpinned this cycle."
    info "Restarting Topic Watch..."
    if TOPIC_WATCH_IMAGE="${IMAGE_REPO}:latest" docker compose up -d && wait_healthy; then HEALTHY=1; fi
fi

if [ "$HEALTHY" = "1" ]; then
    NEW=$(docker compose exec -T topic-watch python -c "from app import __version__; print(__version__)" </dev/null 2>/dev/null || echo "unknown")
    if [ -n "$OWN_IMAGE" ]; then
        warn "Restarted version ${NEW}, the one docker-compose.yml names."
    else
        info "Updated: ${CURRENT} → ${NEW}"
    fi
    info "Database backups: ${INSTALL_DIR}/data/backups/"
    exit 0
fi

# AUG-059: a failed post-update health check must not exit successfully —
# and, since the recorded digest was just advanced above, it must not leave
# the deployment pointed at the new (possibly broken) image either.
error "Health check failed after update!"
# Shown now: the rollback replaces this container, and its logs go with it.
docker compose logs --tail 50 || true
if [ -z "$PREV_IMAGE" ]; then
    warn "No previously recorded image digest to roll back to."
    echo "  Check logs: cd ${INSTALL_DIR} && docker compose logs"
    exit 1
fi

warn "Rolling back to the previously running image: ${PREV_IMAGE}"
upsert_env "TOPIC_WATCH_IMAGE" "$PREV_IMAGE" "$ENV_FILE"
UNIT_ACTIVE=0
if unit_runs_this_install; then
    UNIT_ACTIVE=1
    systemctl --user stop topic-watch || true
fi
# The previous version refuses to start on a database a newer one has migrated.
# Never touch the database unless the container is known to be stopped.
RESTORED=0
if docker compose stop && restore_backup; then RESTORED=1; fi
if [ "$UNIT_ACTIVE" = "1" ]; then
    systemctl --user start topic-watch || docker compose up -d || true
else
    docker compose up -d || true
fi

if wait_healthy; then
    warn "The update failed and was undone. The previous version is running again."
else
    error "The previous version did not pass its health check either."
    echo ""
    echo "  Check logs:    cd ${INSTALL_DIR} && docker compose logs"
    if [ "$RESTORED" != "1" ]; then
        echo "  The database could not be restored automatically. By hand:"
        echo "                 docker compose down"
        echo "                 rm -f data/topic_watch.db-wal data/topic_watch.db-shm"
        echo "                 cp data/backups/<backup>.db data/topic_watch.db"
        echo "                 docker compose up -d"
    fi
fi
exit 1
