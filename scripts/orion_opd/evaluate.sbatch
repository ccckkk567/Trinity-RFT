#!/bin/bash -l
set +x
set -eo pipefail
source "${OPD_REPO:?}/scripts/orion_opd/common.sh"
unset TINKER_API_KEY
job_setup "$1" "$2"
if [[ $1 == collect ]]; then
    cd "$OPD_REPO"
    exec "$ALF_CONTROL/bin/python" "$OPD_SCRIPTS/collect.py"
fi
shift 2
make_local "$OPD_ROOT/eval/$SIZE"
export PYTHONPATH="$RSI_REPO/src"
export RSI_ORION_JIT_TMP="$TMPDIR" RAY_ADDRESS=local RAY_TMPDIR="/tmp/opd-eval-$SLURM_JOB_ID"
export SGLANG_CACHE_DIR="$XDG_CACHE_HOME/sglang" SGLANG_JIT_CACHE_DIR="$XDG_CACHE_HOME/sglang/jit"
mkdir -p "$SGLANG_JIT_CACHE_DIR" "$RAY_TMPDIR"
exec "$PY" -u "$OPD_SCRIPTS/evaluate.py" "$LOCAL" "$@"
