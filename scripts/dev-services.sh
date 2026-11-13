#!/usr/bin/env bash
# Run the MedVision backend natively for development: API (uvicorn) + vision worker + llm worker.
# Usage: scripts/dev-services.sh start|stop|restart|status|logs
# Requires: docker compose up -d postgres redis qdrant ; Ollama running on the host.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RUN="$ROOT/data/run"
LOG="$ROOT/data/logs"
PY="$ROOT/backend/.venv/bin/python"
mkdir -p "$RUN" "$LOG"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false

start_one() { # name, command...
  local name=$1; shift
  if [[ -f "$RUN/$name.pid" ]] && kill -0 "$(cat "$RUN/$name.pid")" 2>/dev/null; then
    echo "$name already running (pid $(cat "$RUN/$name.pid"))"; return
  fi
  # cd first, then background only the command itself so $! is the real process id
  (cd "$ROOT/backend"; nohup "$@" >>"$LOG/$name.log" 2>&1 & echo $! >"$RUN/$name.pid")
  echo "started $name (pid $(cat "$RUN/$name.pid"))"
}

stop_one() {
  local name=$1
  if [[ -f "$RUN/$name.pid" ]]; then
    local pid; pid=$(cat "$RUN/$name.pid")
    if kill -0 "$pid" 2>/dev/null; then
      kill "$pid"; for _ in $(seq 1 30); do kill -0 "$pid" 2>/dev/null || break; sleep 0.5; done
      kill -0 "$pid" 2>/dev/null && kill -9 "$pid"
      echo "stopped $name"
    fi
    rm -f "$RUN/$name.pid"
  fi
}

case "${1:-status}" in
  start)
    start_one api "$PY" -m uvicorn app.main:app --host 127.0.0.1 --port 8000
    start_one worker-vision "$PY" -m app.worker vision
    start_one worker-llm "$PY" -m app.worker llm
    if [[ -d "$ROOT/frontend/.next" ]]; then
      (cd "$ROOT/frontend"; MEDVISION_API_URL=http://127.0.0.1:8000 nohup node_modules/.bin/next start -p 3000 -H 127.0.0.1 \
        >>"$LOG/web.log" 2>&1 & echo $! >"$RUN/web.pid")
      echo "started web (pid $(cat "$RUN/web.pid"))"
    else
      echo "web not built (cd frontend && npm run build)"
    fi ;;
  stop) for n in web api worker-vision worker-llm; do stop_one "$n"; done ;;
  restart) "$0" stop; "$0" start ;;
  status)
    for n in api worker-vision worker-llm web; do
      if [[ -f "$RUN/$n.pid" ]] && kill -0 "$(cat "$RUN/$n.pid")" 2>/dev/null; then echo "$n: running (pid $(cat "$RUN/$n.pid"))"
      else echo "$n: stopped"; fi
    done ;;
  logs) tail -n 50 -f "$LOG"/*.log ;;
  *) echo "usage: $0 start|stop|restart|status|logs"; exit 1 ;;
esac
