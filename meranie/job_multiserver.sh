#!/bin/bash -l
# Test viacerych samostatnych seriovych serverov (kazdy -np 1) na jednej GPU; klient posiela kazdemu serveru 1 poziadavku naraz.
#   sbatch code/job_multiserver.sh
#SBATCH --job-name=ID07-multiserver
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=01:30:00
#SBATCH --no-requeue
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
module purge
module load python/3.13
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"; [[ -f config.json ]] || exit 1
eval "$(python3 code/env.py)"; source code/engine_env.sh
echo "$MODEL_SHA256  $MODEL_PATH" | sha256sum -c - || exit 1
export MODEL_SHA256 LLAMA_API_KEY LLAMA_VERSION LLAMA_CMD
LLAMA_API_KEY="$(openssl rand -hex 16)"
LLAMA_VERSION="$("$LLAMA_SERVER" --version 2>&1 | tr '\n' ' ')"
SERVERS=()
trap 'for p in "${SERVERS[@]}"; do kill $p 2>/dev/null; done' EXIT
failed=0
for K in 2 4 8; do
    ID=$(printf 'ID07-K%03d-R1' "$K"); URLS=(); SERVERS=(); up=1
    for i in $(seq "$K"); do
        PORT="$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')"
        CMD=("$LLAMA_SERVER" -m "$MODEL_PATH" --host 127.0.0.1 --port "$PORT" --offline --no-ui -ngl all -fit off
             -c 8192 -np 1 --no-kv-unified --no-cache-prompt -cram 0
             --jinja --reasoning "$REASONING" --chat-template-kwargs "$TEMPLATE_KWARGS")
        LLAMA_CMD="${CMD[*]} (x$K)"
        "${CMD[@]}" > "server-$SLURM_JOB_ID-K$K-$i.log" 2>&1 &
        SERVERS+=($!); URLS+=("http://127.0.0.1:$PORT")
    done
    for u in "${URLS[@]}"; do
        ok=0; for _ in $(seq 150); do curl -sf "$u/health" >/dev/null && { ok=1; break; }; sleep 2; done
        (( ok )) || up=0
    done
    if (( up )); then
        echo "== $ID, $K serverov, GPU pamat: $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader)"
        python3 -u code/run_multi.py "$ID" --url "$(IFS=,; echo "${URLS[*]}")" --concurrency "$K" && python3 code/check_outputs.py "$ID" || failed=1
    else
        echo "== $ID: server nenabehol"; failed=1
    fi
    for p in "${SERVERS[@]}"; do kill $p 2>/dev/null; wait $p 2>/dev/null; done; SERVERS=()
done
(( failed )) && { echo "MULTI_CIASTOCNY"; exit 1; }
python3 code/check_outputs.py all --finalize && echo MULTI_OK
