#!/bin/bash -l
# Pripravi llama.cpp (raz pre vsetky GGUF modely) a stiahne jeden model. Bez GPU, spusta sa v shelli.
#   bash code/setup.sh
set -euo pipefail
BASE="$(cd "$(dirname "$0")/.." && pwd)"
eval "$(python3 "$BASE/code/env.py")"

used=$(du -s --block-size=1G "$HOME" | cut -f1)
echo "DISK: $HOME ${used} GB, limit ${DISK_LIMIT_GB} GB, model potrebuje asi ${MODEL_GB} GB"
if [[ ! -f "$MODEL_DIR/VERIFIED" ]] && (( used + MODEL_GB + 4 > DISK_LIMIT_GB )); then
    echo "ERROR: nedostatok miesta v limite, najprv zmaz vahy predosleho modelu." >&2; exit 1
fi

fetch() {   # url, ciel, sha256
    if [[ ! -f "$2" ]]; then
        curl -fL --retry 5 -C - -o "$2.part" "$1"
        mv "$2.part" "$2"
    fi
    echo "$3  $2" | sha256sum -c -
}

mkdir -p "$ENGINE_DIR" "$MODEL_DIR"
if [[ ! -f "$ENGINE_DIR/READY" ]]; then
    fetch "$ENGINE_URL" "$ENGINE_DIR/engine.tar.gz" "$ENGINE_SHA256"
    fetch "$CUDART_URL" "$ENGINE_DIR/cudart.tar.gz" "$CUDART_SHA256"
    tar -xzf "$ENGINE_DIR/engine.tar.gz" -C "$ENGINE_DIR"
    tar -xzf "$ENGINE_DIR/cudart.tar.gz" -C "$ENGINE_DIR"
    rm "$ENGINE_DIR/engine.tar.gz" "$ENGINE_DIR/cudart.tar.gz"
    touch "$ENGINE_DIR/READY"
fi
while read -r url path sha bytes; do fetch "$url" "$path" "$sha"; done <<< "$MODEL_FILES"
echo "$MODEL_SHA256" > "$MODEL_DIR/VERIFIED"
source "$BASE/code/engine_env.sh"
"$LLAMA_SERVER" --version
echo "SETUP_OK"
