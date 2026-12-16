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
: "${TINKER_API_KEY:?Inject TINKER_API_KEY via the site environment}"
step=$(python -m trinity.recipes.rsi_opd.progress "$3" | tail -n 1)
if [[ $step == 24 ]]; then exit 0; fi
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
export OPD_RAY_ADDRESS="$ip:$port"
setsid ray start --head --block --node-ip-address="$ip" --port="$port" \
    --num-gpus=1 --num-cpus="${SLURM_CPUS_PER_TASK:-16}" --include-dashboard=false \
    --dashboard-port="$dash" --metrics-export-port="$metrics" --dashboard-agent-listen-port="$agent" \
    --runtime-env-agent-port="$runtime" --temp-dir="$RAY_TMPDIR" --disable-usage-stats \
    > "$TMPDIR/ray.log" 2>&1 &
head_pid=$!
trap 'kill -TERM -- "-$head_pid" 2>/dev/null || true' EXIT
export RAY_ADDRESS="$OPD_RAY_ADDRESS"
ready=false
for i in {1..60}; do
    kill -0 "$head_pid" || { echo "Ray failed, see $TMPDIR/ray.log"; exit 1; }
    if ray status --address="$RAY_ADDRESS" >/dev/null 2>&1; then
        ready=true
        break
    fi
    sleep 2
done
if [[ $ready != true ]]; then
    echo "Ray did not start, see $TMPDIR/ray.log" >&2
    exit 1
fi
trinity run --config "$OPD_EXAMPLE/alfworld.yaml"
python -m trinity.recipes.rsi_opd.progress verify
