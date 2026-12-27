#!/bin/bash -l
# Stress test subeznosti: pre kazdu uroven novy llama-server s danym poctom slotov, tie iste poziadavky.
#   sbatch --job-name=<ID>-stress --time=HH:MM:SS code/job_stress.sh
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --no-requeue
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
module purge
module load python/3.13
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"; [[ -f config.json ]] || exit 1
eval "$(python3 code/env.py)"; source code/engine_env.sh
# Hash vah overil setup.sh (VERIFIED); tu len velkost, aby GPU necakala na citanie desiatok GB
[[ "$(cat "$MODEL_DIR/VERIFIED")" == "$MODEL_SHA256" ]] || { echo "ERROR: najprv spusti code/setup.sh" >&2; exit 1; }
while read -r url path sha bytes; do
    [[ "$(stat -c %s "$path")" == "$bytes" ]] || { echo "ERROR: zla velkost $path" >&2; exit 1; }
done <<< "$MODEL_FILES"
export MODEL_SHA256 LLAMA_API_KEY LLAMA_VERSION LLAMA_CMD
LLAMA_API_KEY="$(openssl rand -hex 16)"
LLAMA_VERSION="$("$LLAMA_SERVER" --version 2>&1 | tr '\n' ' ')"
SERVER=""
trap '[[ -n "$SERVER" ]] && kill $SERVER 2>/dev/null' EXIT
failed=0
for step in $STRESS; do
    N=${step%%:*}; ID=${step#*:}
    PORT="$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')"
    CMD=("$LLAMA_SERVER" -m "$MODEL_PATH" --host 127.0.0.1 --port "$PORT" --offline --no-ui -ngl all -fit off
         -c $((N * 8192)) -np "$N" --no-kv-unified --no-cache-prompt -cram 0
         --jinja --reasoning "$REASONING" --chat-template-kwargs "$TEMPLATE_KWARGS")
    LLAMA_CMD="${CMD[*]}"
    "${CMD[@]}" > "server-$SLURM_JOB_ID-$ID.log" 2>&1 &
    SERVER=$!; up=0
    for _ in $(seq 1200); do
        curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && { up=1; break; }
        kill -0 $SERVER 2>/dev/null || break
        sleep 2
    done
    if (( up )); then
        echo "== $ID, GPU pamat: $(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | awk -F', *' -v p=$SERVER '$1==p {print $2}') MB"
        python3 -u code/run_measurement.py "$ID" --url "http://127.0.0.1:$PORT" --concurrency "$N" && python3 code/check_outputs.py "$ID" || failed=1
    else
        echo "== $ID: server nenabehol"; tail -5 "server-$SLURM_JOB_ID-$ID.log"; mkdir -p outputs; echo "$ID job $SLURM_JOB_ID" >> outputs/stress_nespustene.txt
    fi
    kill $SERVER 2>/dev/null; wait $SERVER 2>/dev/null; SERVER=""
done
(( failed )) && { echo "STRESS_CIASTOCNY"; exit 1; }
echo STRESS_OK
