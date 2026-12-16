#!/usr/bin/env bash
set +x
set -eo pipefail
OPD_REPO=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
export OPD_REPO
source "$OPD_REPO/scripts/orion_opd/common.sh"

invalid() { echo "$1" >&2; exit 2; }
action=${1:-}
[[ $action ]] || invalid "Expected path, prepare, train, resume, eval or collect"
shift
targets=()
eval_args=()
step=""
split=""
r0_run=""
case "$action" in
    path)
        [[ $# == 1 ]] || invalid "path requires one target"
        select_size "$1"
        printf '%s\n' "$OPD_RUN_DIR"
        exit 0 ;;
    collect)
        if [[ $# == 1 && $1 == --local ]]; then
            if command -v python3 >/dev/null; then run_collect python3; else run_collect python; fi
        fi
        [[ $# == 0 ]] || invalid "collect accepts only --local" ;;
    prepare)
        [[ $# == 0 ]] || invalid "prepare takes no arguments" ;;
    train|resume|eval)
        while [[ $# -gt 0 && $1 != -* ]]; do
            [[ $1 == alf08 || $1 == alf4 ]] || invalid "Unknown target $1"
            [[ $1 != "${targets[0]:-}" && ${#targets[@]} -lt 2 ]] || invalid "Duplicate target $1"
            targets+=("$1")
            shift
        done
        (( ${#targets[@]} )) || invalid "Missing target"
        if [[ $action == eval && ${#targets[@]} != 1 ]]; then invalid "eval requires one target"; fi
        while (( $# )); do
            [[ $# -ge 2 && -n $2 ]] || invalid "Missing value for $1"
            case "$1" in
                --r0-run)
                    [[ ! $r0_run && ${#targets[@]} == 1 && $2 == /* && -d $2 && -r $2 && -x $2 ]] ||
                        invalid "Use --r0-run once with one target and an accessible absolute directory"
                    r0_run=$2 ;;
                --step)
                    [[ $action == eval && ! $step && $2 =~ ^(0|8|16|24)$ ]] || invalid "Invalid --step"
                    step=$2 ;;
                --split)
                    [[ $action == eval && ! $split && $2 =~ ^(dev|official_dev|test)$ ]] || invalid "Invalid --split"
                    split=$2 ;;
                *) invalid "Unexpected argument $1" ;;
            esac
            eval_args+=("$1" "$2")
            shift 2
        done
        if [[ $r0_run && $step && $step != 0 ]]; then invalid "--r0-run requires R0"; fi
        if [[ $split == test && ( $step == 8 || $step == 16 ) ]]; then invalid "No Test at $step"; fi ;;
    *) invalid "Unknown command $action" ;;
esac

site_setup
: "${ACCOUNT:?Set the Orion ACCOUNT}"
exec 9>"$OPD_LOG/submit.lock"
flock -n 9 || { echo "Another submission in progress" >&2; exit 1; }
active=$(squeue -h -u "$USER" -o '%i|%T|%r')
running() {
    local label=$1 recorded job state reason
    [[ -s $OPD_LOG/$label.id ]] || return 1
    recorded=$(cat "$OPD_LOG/$label.id")
    while IFS='|' read -r job state reason; do
        [[ $job == "$recorded" ]] || continue
        if [[ $action == resume && $label == evaluate-* && $state == PENDING &&
              $reason == DependencyNeverSatisfied ]]; then
            echo "Ignoring unsatisfiable evaluation $job. Optional: scancel $job" >&2
            return 1
        fi
        echo "Active $label job $job ($state $reason)" >&2
        return 0
    done <<< "$active"
    return 1
}

submitted=()
submission_failed() {
    echo "Submission failed for $1 ($2). Already submitted IDs: ${submitted[*]:-none}" >&2
    if [[ $1 == evaluate && $3 ]]; then
        echo "After training succeeds, run: bash scripts/orion_opd/submit.sh eval $2" >&2
    fi
    exit 1
}

submit_job() {
    local kind=$1 target=$2 dependency=$3
    shift 3
    local label="$kind-$target" job directory
    local opts=()
    if [[ $kind == prepare || $kind == collect ]]; then
        directory=$OPD_ROOT
        opts=(-p "${CPU_QUEUE:-ioqueue}" -c "${CPU_CPUS:-8}" -t "${CPU_TIME:-06:00:00}")
    else
        directory=$OPD_RUN_DIR
        local limit="${GPU_TIME:-18:00:00}"
        if [[ $kind == evaluate ]]; then limit="${EVAL_TIME:-12:00:00}"; fi
        opts=(-p "${GPU_QUEUE:-testqueue,h200p}" -t "$limit" --gres=gpu:1 -c "${GPU_CPUS:-16}")
        if [[ -n ${GPU_MEM:-} ]]; then opts+=(--mem="$GPU_MEM"); fi
    fi
    if [[ $dependency ]]; then opts+=(--dependency="afterok:$dependency" --kill-on-invalid-dep=yes); fi
    local script=$kind
    if [[ $kind == collect ]]; then script=evaluate; fi
    job=$(
        if [[ $kind != train ]]; then unset TINKER_API_KEY; fi
        sbatch --parsable -A "$ACCOUNT" -N 1 -n 1 --chdir="$OPD_REPO" -J "opd-$label" \
            -o "$OPD_LOG/%x-%j.out" "${opts[@]}" "$OPD_SCRIPTS/$script.sbatch" "$kind" "$target" "$@"
    ) || submission_failed "$kind" "$target" "$dependency"
    id=${job%%;*}
    [[ $id =~ ^[0-9]+$ ]] || submission_failed "$kind" "$target" "$dependency"
    submitted+=("$id")
    echo "$id" > "$OPD_LOG/$label.id"
    printf '%s\t%s\t%s\t%s\t%s\n' "$id" "$kind" "$target" "$directory" \
        "$OPD_LOG/opd-$label-$id.out" | tee -a "$OPD_LOG/jobs.tsv"
}

if [[ $action == prepare || $action == collect ]]; then
    if running "$action-all"; then exit 0; fi
    submit_job "$action" all ""
    exit 0
fi

# Validate every target from the same queue snapshot before the first sbatch.
dependency=""
if running prepare-all; then dependency=$(cat "$OPD_LOG/prepare-all.id"); fi
for group in "${targets[@]}"; do
    select_size "$group"
    if running "train-$group" || running "evaluate-$group"; then exit 1; fi
    if [[ ! -s $OPD_RUN_DIR/attempts.jsonl ]]; then
        [[ $action == train ]] || invalid "No training history for $group. Use train"
        if compgen -G "$OPD_RUN_DIR/global_step_*" >/dev/null; then
            invalid "Checkpoint conflict without attempt history for $group"
        fi
    elif [[ ! -s $OPD_RUN_DIR/finished.json && $action != resume ]]; then
        invalid "Use bash scripts/orion_opd/submit.sh resume $group"
    fi
done

for group in "${targets[@]}"; do
    select_size "$group"
    if [[ $action == eval || ( $action == train && -s $OPD_RUN_DIR/attempts.jsonl &&
                              -s $OPD_RUN_DIR/finished.json ) ]]; then
        submit_job evaluate "$group" "" "${eval_args[@]}"
    else
        submit_job train "$group" "$dependency" "$action"
        submit_job evaluate "$group" "$id" "${eval_args[@]}"
    fi
done
