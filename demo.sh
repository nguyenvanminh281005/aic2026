#!/usr/bin/env bash
# Turn the web demo on/off and see whether the GPU models are loaded or idle.
#   bash demo.sh start | stop | restart | rebuild | status | logs [service] | requests [filters]
#   bash demo.sh requests --help     who searched what, from where (backend/scripts/query_logs.py)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
API="${API:-http://127.0.0.1:8000}"
compose() { docker compose -f "$ROOT/docker-compose.yml" "$@"; }

milvus_up() {
    if ! docker ps --format '{{.Names}}' | grep -qx milvus-standalone; then
        echo "Milvus is down, starting it first..."
        bash "$ROOT/vectordb/launch.sh" start
    fi
}

fmt_secs() {
    local s=$1
    if ((s < 60)); then echo "${s}s"
    elif ((s < 3600)); then echo "$((s / 60))m$((s % 60))s"
    else echo "$((s / 3600))h$((s % 3600 / 60))m"; fi
}

status() {
    compose ps
    echo
    local health
    if ! health=$(curl -fsS --max-time 5 "$API/api/health" 2>/dev/null); then
        echo "server: unreachable at $API (starting up, or stopped)"
        return 1
    fi

    echo "server: $(jq -r .status <<<"$health") · keyframes: $(jq -r .keyframes <<<"$health")"
    local after
    after=$(jq -r '.idle.unload_after_minutes // empty' <<<"$health")
    if [[ -z $after ]]; then
        echo "models: $(jq -c .models_loaded <<<"$health")  (rebuild the backend to see idle times)"
    else
        local policy="unload after ${after%.0} min"
        [[ $after == 0 || $after == 0.0 ]] && policy="never unloaded"
        echo "models (${policy}):"
        jq -r '.idle.models | to_entries[] | "\(.key) \(.value.loaded) \(.value.idle_s) \(.value.loads)"' <<<"$health" |
            while read -r name loaded idle loads; do
                if [[ $loaded == true ]]; then state="loaded  "; else state="sleeping"; fi
                printf '  %-14s %s · idle %-7s · loads: %s\n' "$name" "$state" "$(fmt_secs "$idle")" "$loads"
            done
    fi

    if command -v nvidia-smi >/dev/null; then
        nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits |
            awk -F', ' '{printf "GPU:    %.1f/%.0f GB used (all processes) · util %s%%\n", $1/1024, $2/1024, $3}'
    fi
}

case "${1:-status}" in
    start | on)   milvus_up; compose up -d ;;
    stop | off)   compose stop ;;
    restart)      compose restart ;;
    rebuild)      milvus_up; compose up -d --build ;;
    status | st)  status ;;
    logs)         shift; compose logs -f --tail=100 "${@:-backend}" ;;
    requests | req) shift; python3 "$ROOT/backend/scripts/query_logs.py" "$@" ;;
    *)            sed -n 2,4p "$0"; exit 1 ;;
esac
