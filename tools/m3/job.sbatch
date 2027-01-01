#!/bin/bash
# One Slurm job of a tb_landscape run on M3, submitted by tools/m3/launch.sh from the clone on M3,
# which is the job's working directory. Account, time, CPUs, memory, job name, log file and
# TB_LANDSCAPE_RESULTS come from the sbatch command line (docs/remote-running.md).
#
#   sbatch [options] tools/m3/job.sbatch tools/run_landscape_stage.py --run RUN_ID ...
#SBATCH --ntasks=1

set -euo pipefail
echo "job ${SLURM_JOB_ID} on $(hostname), $(date -u +%Y-%m-%dT%H:%M:%SZ), commit $(git rev-parse --short HEAD)," \
     "${SLURM_CPUS_PER_TASK} CPUs, results in ${TB_LANDSCAPE_RESULTS}"
exec "${TB_LANDSCAPE_PIXI:-pixi}" run --frozen python "$@"
