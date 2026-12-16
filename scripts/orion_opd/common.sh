# Shared by the submitter and Slurm jobs. Use the checkout paths even in Slurm's spool.
set +x
set -eo pipefail
umask 077
export WORK="${WORK:-/scratch/prjsnnn0000269/Students/shuming/cjk}"
export OPD_REPO="${OPD_REPO:-$WORK/code/Trinity-RFT}"
export RSI_REPO="${RSI_REPO:-$WORK/code/RSIforTeaching}"
export OPD_ROOT="${OPD_ROOT:-$WORK/outputs/opd}"
export OPD_LOG="${OPD_LOG:-$WORK/logs/opd}"
export OPD_ENV="${OPD_ENV:-$WORK/envs/trinity-kimi-opd}"
export OPD_TASK_DIR="$OPD_ROOT/tasks"
export OPD_SCRIPTS="$OPD_REPO/scripts/orion_opd"
export OPD_EXAMPLE="$OPD_REPO/examples/rsi_alfworld_opd"

site_setup() {
    export REPO="$RSI_REPO"
    cd "$RSI_REPO"
    source scripts/appworld/environment.sh
    cd "$OPD_REPO"
    export ALF_CONTROL="${ALF_CONTROL:-$WORK/envs/alfworld}"
    export ALFWORLD_DATA="${ALFWORLD_DATA:-$WORK/data/alfworld}"
    unset AZURE_OPENAI_API_KEY RAY_ADDRESS PYTHONPATH PYTHONHOME
    mkdir -p "$OPD_LOG"
}

select_size() {
    case "$1" in
        alf08) SIZE=0.8B; export OPD_TARGET_TOKENS="${ALF08_TARGET_TOKENS:-65536}" OPD_OFFLOAD_POLICY=false ;;
        alf4) SIZE=4B; export OPD_TARGET_TOKENS="${ALF4_TARGET_TOKENS:-16384}" OPD_OFFLOAD_POLICY="${ALF4_OFFLOAD_POLICY:-false}" ;;
        *) echo "Expected alf08 or alf4" >&2; exit 2 ;;
    esac
    export SIZE OPD_TARGET="$1" OPD_VARIANT="qwen3.5-$SIZE" OPD_METHOD=pure_opd OPD_SEED=42
    export OPD_CKPT_ROOT="$OPD_ROOT/main/alfworld" OPD_RUN_NAME="seed-$OPD_SEED"
    export OPD_RUN_DIR="$OPD_CKPT_ROOT/$OPD_VARIANT/$OPD_METHOD/$OPD_RUN_NAME"
    export OPD_STUDENT_SPEC="$OPD_ROOT/inputs/$SIZE.json"
}

run_collect() {
    unset TINKER_API_KEY
    local python_bin=$1 target dirs=()
    for target in alf08 alf4; do
        select_size "$target"
        dirs+=("$OPD_RUN_DIR")
    done
    exec "$python_bin" "$OPD_SCRIPTS/collect.py" "${dirs[@]}"
}

job_setup() {
    site_setup
    if [[ $1 != train ]]; then unset TINKER_API_KEY; fi
    export TMPDIR="$WORK/tmp/opd-${SLURM_JOB_ID:?}"
    export PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
    export TIKTOKEN_CACHE_DIR="$WORK/data/tiktoken"
    export XDG_CACHE_HOME="$WORK/downloads/cache" HF_HOME="$WORK/downloads/huggingface"
    mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$TIKTOKEN_CACHE_DIR"
    if [[ -n ${PYTHON_MODULE:-} ]]; then module purge; module load "$PYTHON_MODULE"; fi
    if [[ $1 != collect ]] && (( ${#GPU_MODULES[@]} )); then module load "${GPU_MODULES[@]}"; fi
    if [[ $1 == train || $1 == evaluate ]]; then
        select_size "$2"
        exec 8>"$OPD_LOG/$2.run.lock"
        flock -n 8 || { echo "Another writer for $2" >&2; exit 1; }
    fi
}

make_local() {
    cd "$RSI_REPO"
    LOCAL="$TMPDIR/local.yaml"
    PY="$ALF_CONTROL/bin/python"
    PYTHONPATH="$RSI_REPO/src" "$PY" scripts/orion/local_settings.py alfworld "$1" "$LOCAL"
}
