#!/bin/bash -l
# Jeden SLURM job = jedno meranie. Spustaj z adresara balika:
#   sbatch --job-name=ID07-smoke --time=00:20:00 code/job.sh smoke
#   sbatch --job-name=ID07-M2-R1 code/job.sh ID07-M2-R1
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
module purge
module load python/3.13
set -euo pipefail
WHAT="${1:?zadaj Run ID alebo smoke}"
cd "$SLURM_SUBMIT_DIR"
[[ -f config.json ]] || { echo "ERROR: spusti sbatch z adresara balika" >&2; exit 1; }
eval "$(python3 code/env.py)"
source code/engine_env.sh
# Hash vah overil setup.sh (VERIFIED); tu len velkost, aby GPU necakala na citanie desiatok GB
[[ "$(cat "$MODEL_DIR/VERIFIED")" == "$MODEL_SHA256" ]] || { echo "ERROR: najprv spusti code/setup.sh" >&2; exit 1; }
while read -r url path sha bytes; do
    [[ "$(stat -c %s "$path")" == "$bytes" ]] || { echo "ERROR: zla velkost $path" >&2; exit 1; }
done <<< "$MODEL_FILES"

export MODEL_SHA256 LLAMA_API_KEY LLAMA_VERSION LLAMA_CMD
LLAMA_API_KEY="$(openssl rand -hex 16)"
LLAMA_VERSION="$("$LLAMA_SERVER" --version 2>&1 | tr '\n' ' ')"
PORT="$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')"
CMD=("$LLAMA_SERVER" -m "$MODEL_PATH" --host 127.0.0.1 --port "$PORT" --offline --no-ui -ngl all -fit off
     -c "$CTX_TOTAL" -np "$PARALLEL" --no-kv-unified --no-cache-prompt -cram 0
     --jinja --reasoning "$REASONING" --chat-template-kwargs "$TEMPLATE_KWARGS")
LLAMA_CMD="${CMD[*]}"
"${CMD[@]}" > "server-$SLURM_JOB_ID.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null; wait $SERVER 2>/dev/null || true' EXIT

for _ in $(seq 1200); do
    curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && break
    kill -0 $SERVER 2>/dev/null || { tail -30 "server-$SLURM_JOB_ID.log" >&2; echo "ERROR: server spadol" >&2; exit 1; }
    sleep 2
done
curl -sf "http://127.0.0.1:$PORT/health" >/dev/null || { echo "ERROR: server nenabehol do 40 minut" >&2; exit 1; }

# Model musi byt na GPU, nie na CPU
gpu_mb="$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | awk -F', *' -v p=$SERVER '$1==p {s+=$2} END {print s+0}')"
echo "GPU pamat servera: ${gpu_mb} MB (vahy asi ${MODEL_GB} GB)"
(( gpu_mb >= MODEL_GB * 800 )) || { echo "ERROR: model nie je cely na GPU" >&2; exit 1; }

URL="http://127.0.0.1:$PORT"
if [[ "$WHAT" == smoke ]]; then
    [[ -d outputs_smoke ]] && mv outputs_smoke "outputs_smoke_old_$SLURM_JOB_ID"
    for run in $(python3 -c "import sys; sys.path.insert(0,'code'); import common; print(*common.load_config()['smoke_runs'])"); do
        python3 -u code/run_measurement.py "$run" --url "$URL" --smoke 5 --tag a
        python3 -u code/run_measurement.py "$run" --url "$URL" --smoke 5 --tag b
    done
    python3 code/check_outputs.py --smoke
else
    python3 -u code/run_measurement.py "$WHAT" --url "$URL"
    python3 code/check_outputs.py "$WHAT"
fi
echo "JOB_OK $WHAT"
