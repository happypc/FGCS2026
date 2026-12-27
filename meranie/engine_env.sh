# Najde llama-server a jeho kniznice v ENGINE_DIR (source zo setup.sh a job.sh).
LLAMA_SERVER="$(find "$ENGINE_DIR" -name llama-server -type f | head -1)"
[[ -n "$LLAMA_SERVER" ]] || { echo "ERROR: llama-server nenajdeny v $ENGINE_DIR" >&2; exit 1; }
LIBS="$(find "$ENGINE_DIR" -name '*.so*' -exec dirname {} \; | sort -u | paste -sd: -)"
export LD_LIBRARY_PATH="$LIBS${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
