#!/usr/bin/env bash
set +x
set -eo pipefail
source "$(dirname "$0")/common.sh"
: "${ACCOUNT:?Set the Orion ACCOUNT}"
exec 9>"$OPD_LOG/submit.lock"
flock -n 9 || { echo "Another submission in progress" >&2; exit 1; }
action=${1:?prepare | train | resume | eval | collect}
shift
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

submit_job() {
    local kind=$1 target=$2 dependency=$3
    shift 3
    local label="$kind-$target" job
    local opts=()
    if [[ $kind == prepare || $kind == collect ]]; then
        opts=(-p "${CPU_QUEUE:-ioqueue}" -c "${CPU_CPUS:-8}" -t "${CPU_TIME:-06:00:00}")
    else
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
    )
    id=${job%%;*}
    [[ $id =~ ^[0-9]+$ ]]
    echo "$id" > "$OPD_LOG/$label.id"
    printf '%s\t%s\t%s\t%s\t%s\n' "$id" "$kind" "$target" "${OPD_RUN_DIR:-$OPD_ROOT}" \
        "$OPD_LOG/opd-$label-$id.out" | tee -a "$OPD_LOG/jobs.tsv"
    active+=$'\n'"$id|PENDING|Submitted"
}

case "$action" in
    prepare|collect)
        if running "$action-all"; then echo "$action already queued"; exit 0; fi
        submit_job "$action" all "" ;;
    train|resume|eval)
        [[ $# -ge 1 ]] || exit 2
        dependency=""
        if running prepare-all; then dependency=$(cat "$OPD_LOG/prepare-all.id"); fi
        while (( $# )); do
            group=$1; shift
            select_size "$group"
            if running "train-$group" || running "evaluate-$group"; then
                echo "Already active: $group" >&2; exit 1
            fi
            if [[ $action == eval ]]; then
                submit_job evaluate "$group" "" "$@"
                break
            fi
            if [[ $action == train && -s $OPD_RUN_DIR/attempts.jsonl && ! -s $OPD_RUN_DIR/finished.json ]]; then
                echo "Use bash scripts/orion_opd/submit.sh resume $group" >&2; exit 1
            fi
            if [[ -s $OPD_RUN_DIR/finished.json && $action == train ]]; then
                submit_job evaluate "$group" ""
            else
                submit_job train "$group" "$dependency" "$action"
                submit_job evaluate "$group" "$id"
            fi
        done ;;
    *) echo "Unknown command: $action" >&2; exit 2 ;;
esac
