#!/usr/bin/env bash
# Submit a landscape-stage run to Slurm, from this repository's clone on M3 (log in to M3, cd here).
#
#   tools/m3/launch.sh 24:00:00 --warmup 1000 --samples 1000 --chains 8   # new run
#   tools/m3/launch.sh 24:00:00 --resume RUN_ID                           # finish a run that timed out
#   tools/m3/launch.sh 12:00:00 --extend RUN_ID 500                       # 500 more draws per chain
#
# The first argument is the Slurm walltime. A new run gets a run ID made here, before submitting:
# the UTC time and the short git commit (20261203T041512Z-e3f2e3a). The run's folder,
# results/landscape_stage/<run ID>/, holds everything: results, run.json, and each job's log
# (slurm-<job ID>.out). Resume and extend keep the same ID. See docs/remote-running.md.
# Account and memory per CPU: $TB_LANDSCAPE_ACCOUNT (default sh30), $TB_LANDSCAPE_MEM_PER_CPU (default 4G).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
[ $# -ge 1 ] || { sed -n '2,7p' "${BASH_SOURCE[0]}"; exit 1; }
TIME=$1; shift
RESULTS="$PWD/results"

case "${1:-}" in
  --resume|--extend)
    RUN=${2:?run ID}
    RUN_DIR="$RESULTS/landscape_stage/$RUN"
    [ -f "$RUN_DIR/run.json" ] || { echo "no run $RUN in $RESULTS/landscape_stage" >&2; exit 1; }
    CHAINS=$(sed -n 's/^  "chains": \([0-9]*\),\{0,1\}$/\1/p' "$RUN_DIR/run.json" | head -1)
    if [ "$1" = --resume ]; then ARGS=(--run "$RUN" --resume); else ARGS=(--run "$RUN" --extend "${3:?number of draws}"); fi
    ;;
  *)
    if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
      echo "uncommitted changes to tracked files: the run ID's commit would not describe the code" >&2; exit 1
    fi
    RUN="$(date -u +%Y%m%dT%H%M%SZ)-$(git rev-parse --short=7 HEAD)"
    RUN_DIR="$RESULTS/landscape_stage/$RUN"
    CHAINS=4  # the runner's default
    for ((i = 1; i <= $#; i++)); do [ "${!i}" = --chains ] && { j=$((i + 1)); CHAINS=${!j}; }; done
    ARGS=(--run "$RUN" "$@")
    ;;
esac

mkdir -p "$RUN_DIR"
JOB=$(sbatch --parsable --account="${TB_LANDSCAPE_ACCOUNT:-sh30}" --time="$TIME" --cpus-per-task="$CHAINS" \
  --mem-per-cpu="${TB_LANDSCAPE_MEM_PER_CPU:-4G}" --job-name="tb_landscape.$RUN" --output="$RUN_DIR/slurm-%j.out" \
  --export=ALL,TB_LANDSCAPE_RESULTS="$RESULTS" tools/m3/job.sbatch tools/run_landscape_stage.py "${ARGS[@]}")
echo "run $RUN: job $JOB, $CHAINS CPUs, walltime $TIME"
echo "  log:    tail -f $RUN_DIR/slurm-$JOB.out"
echo "  queue:  squeue -u \$USER"
