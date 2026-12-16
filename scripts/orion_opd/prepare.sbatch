#!/bin/bash -l
set +x
set -eo pipefail
source "${OPD_REPO:?}/scripts/orion_opd/common.sh"
unset TINKER_API_KEY
job_setup prepare
exec 8>"$OPD_LOG/prepare.lock"
flock -n 8
if [[ ! -f $OPD_ENV/.opd-ready ]]; then
    if [[ ! -x $OPD_ENV/bin/python ]]; then
        "${CONTROL_PYTHON:-python3.12}" -m venv "$OPD_ENV"
    fi
    [[ -f $OPD_ENV/pyvenv.cfg && $OPD_ENV != "$ALF_CONTROL" ]]
    py="$OPD_ENV/bin/python"
    "$py" -m pip install uv
    "$OPD_ENV/bin/uv" pip install --python "$py" \
        --overrides scripts/install/trinity-overrides.txt -e '.[vllm]' 'verl==0.8.0' \
        'tinker>=0.38' 'tml-renderers>=0.5.2' \
        'tinker-cookbook @ git+https://github.com/thinking-machines-lab/tinker-cookbook.git@203f9b627df3fd16d1e5cbc3fb141eab129eb7fe'
    (cd "$TMPDIR" && "$py" "$OPD_REPO/scripts/install/install_flash_attn.py")
    touch "$OPD_ENV/.opd-ready"
fi
make_local "$OPD_ROOT"
PYTHONPATH="$RSI_REPO/src" "$PY" "$OPD_EXAMPLE/prepare.py" "$LOCAL"
echo "Prepared $OPD_TASK_DIR and $OPD_ROOT/inputs"
