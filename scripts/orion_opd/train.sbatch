#!/bin/bash -l
set +x
set -eo pipefail
source "${OPD_REPO:?}/scripts/orion_opd/common.sh"
job_setup train "$2"
export PATH="$OPD_ENV/bin:$PATH"
export OPD_DEVICE="${CUDA_VISIBLE_DEVICES:?Missing allocated GPU}"
[[ $OPD_DEVICE =~ ^([0-9]+|GPU-[[:xdigit:]-]+)$ ]] || { echo "Expected one GPU"; exit 1; }
export OPD_ATTEMPT_ID="$SLURM_JOB_ID-${SLURM_RESTART_COUNT:-0}"
export OPD_NAMESPACE="opd-$2-$OPD_ATTEMPT_ID"
OPD_STUDENT=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["model_path"])' "$OPD_STUDENT_SPEC")
export OPD_STUDENT
step=$(python -m trinity.recipes.rsi_opd.progress "$3" | tail -n 1)
if [[ $step == 24 ]]; then exit 0; fi
: "${TINKER_API_KEY:?Inject TINKER_API_KEY via the site environment}"
export TINKER_API_KEY
export RAY_TMPDIR="/tmp/$OPD_NAMESPACE"
mkdir -p "$RAY_TMPDIR"
ip=$(hostname -I | awk '{print $1}')
read -r port dash metrics agent runtime < <(python - <<'PY'
import socket
sockets = [socket.socket() for _ in range(5)]
for s in sockets:
    s.bind(("", 0))
print(*(s.getsockname()[1] for s in sockets))
PY
)
# Non-interactive Bash starts each setsid child outside job control. Only use
# a negative target when the new process group is actually present.
stop_child() {
    local pid=$1 target tick
    [[ $pid ]] || return 0
    if kill -0 -- "-$pid" 2>/dev/null; then
        target=-$pid
    elif jobs -pr | grep -Fxq "$pid"; then
        # Received a signal before the child entered its own session.
        target=$pid
    else
        return 0
    fi
    kill -TERM -- "$target" 2>/dev/null || return 0
    for tick in {1..5}; do
        kill -0 -- "$target" 2>/dev/null || return 0
        sleep 1
    done
    if kill -0 -- "$target" 2>/dev/null; then
        kill -KILL -- "$target" 2>/dev/null || true
    fi
}
cleanup() {
    local status=$?
    trap - EXIT
    trap '' TERM INT
    set +e
    stop_child "${train_pid:-}"
    stop_child "${head_pid:-}"
    exit "$status"
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
export OPD_RAY_ADDRESS="$ip:$port"
ray_log="$OPD_LOG/opd-ray-$SLURM_JOB_ID.log"
printf '\n=== attempt %s ===\n' "$OPD_ATTEMPT_ID" >> "$ray_log"
setsid ray start --head --block --node-ip-address="$ip" --port="$port" \
    --num-gpus=1 --num-cpus="${SLURM_CPUS_PER_TASK:-16}" --include-dashboard=false \
    --dashboard-port="$dash" --metrics-export-port="$metrics" --dashboard-agent-listen-port="$agent" \
    --runtime-env-agent-port="$runtime" --temp-dir="$RAY_TMPDIR" --disable-usage-stats \
    >> "$ray_log" 2>&1 8>&- &
head_pid=$!
export RAY_ADDRESS="$OPD_RAY_ADDRESS"
ready=false
for i in {1..60}; do
    kill -0 "$head_pid" || { echo "Ray failed, see $ray_log"; exit 1; }
    if ray status --address="$RAY_ADDRESS" >/dev/null 2>&1 8>&-; then
        ready=true
        break
    fi
    sleep 2
done
if [[ $ready != true ]]; then
    echo "Ray did not start, see $ray_log" >&2
    exit 1
fi
setsid trinity run --config "$OPD_EXAMPLE/alfworld.yaml" 8>&- &
train_pid=$!
wait "$train_pid"
python -m trinity.recipes.rsi_opd.progress verify
