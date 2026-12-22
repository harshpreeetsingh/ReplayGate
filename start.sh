set -eu
export PUBLIC_HOST="${PUBLIC_HOST:-${RAILWAY_PUBLIC_DOMAIN:-${SPACE_HOST:-}}}"
: "${PUBLIC_HOST:?Set the public DNS hostname without a scheme}"
ollama serve &
model_pid=$!
trap 'kill "$model_pid" 2>/dev/null || true' EXIT
for attempt in 1 2 3 4 5 6 7 8 9 10; do
    if ollama show qwen2.5:0.5b >/dev/null 2>&1; then
        exec uvicorn main:app --host 0.0.0.0 --port "${PORT:-7860}" --no-access-log
    fi
    sleep 1
done
exit 1
