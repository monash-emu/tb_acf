# Running fits on M3, and run IDs

The cohort-stage fit takes hours (100 warm-up and 100 draws on 4 chains took 4.2 hours on a
laptop), so longer fits run on M3 (MASSIVE). You log in to M3 and launch them from this
repository's clone there, as for `tb_macroeconomics`.

## Run IDs: one name per run

Every fit, on M3 or on a laptop, gets one **run ID** when it is launched, and that ID names
everything about it:

```
results/cohort_stage/20261203T041512Z-e3f2e3a/        <- UTC launch time - short git commit
```

- **It is made before the job is submitted**, so it is known from the moment of launch.
  Resuming and extending a run keep the same ID.
- **It sorts by launch time and names the code that ran.** Launching refuses uncommitted
  changes to tracked files, so the commit describes the code.
- **Slurm job IDs are recorded, never used as names.** Each job that works on a run (the first,
  resumes, extensions) is added to the `jobs` list in the run's `run.json`, and writes its log
  to `slurm-<job ID>.out` in the run folder. Slurm job names are `tb_acf.<run ID>`.
- **Files inside a run folder have fixed names** (`posterior.nc`, `summary.csv`, ...). The folder
  is the identity, so nothing inside needs a timestamp.

`run.json` holds the run ID, stage, commit, branch, number of chains, `status` (`running`,
`finished`, `failed`), and the jobs. A job killed at its walltime has no chance to write
anything, so its status stays `running`; `squeue -u $USER` shows whether it is still going.

Run IDs are made by `tb_acf.runs` (`new_run_id`) for local runs and by `tools/m3/launch.sh` on
M3, in the same form. Folders named by hand before run IDs (such as `dev_100x100`) still work
wherever a run is named, but they are never picked as `latest`.

**Which cohort-stage run the rest of the code reads.** Notebook 03 reads `COHORT_STAGE_RESULTS` (`tb_acf.cohort_stage.summary`): the newest run in
`results/cohort_stage/` on the main analysis's 6 x 6 grid whose `run.json` says it finished, or the run named in the environment
variable `TB_ACF_COHORT_RUN`:

```bash
TB_ACF_COHORT_RUN=20261203T041512Z-e3f2e3a pixi run check
```

## Setting up on M3 (once)

Log in to M3, then:

```bash
git clone https://github.com/monash-emu/tb_acf.git   # the repository is public: no key or token needed
cd tb_acf
pixi install --frozen                                # this project's environment, exactly as in pixi.lock
```

`pixi install` takes a few minutes the first time. The environment is 1.0 GB on a Mac, and
M3 home directories are small, so the clone can go in `sh30`'s project space instead.

## Running

On M3, in the clone:

```bash
git pull && pixi install --frozen                                  # the code to run, and its environment
tools/m3/launch.sh 24:00:00 --warmup 1000 --samples 1000 --chains 8   # a new run
squeue -u $USER                                                    # queued and running jobs
tail -f results/cohort_stage/RUN_ID/slurm-JOB_ID.out               # a job's progress
tools/m3/launch.sh 24:00:00 --resume RUN_ID                        # finish a run that timed out
tools/m3/launch.sh 12:00:00 --extend RUN_ID 500                    # 500 more draws per chain
scancel --name=tb_acf.RUN_ID                                       # cancel a run's jobs
```

The first argument of `launch.sh` is the Slurm walltime. For a new run, the rest goes to
`tools/run_cohort_stage.py` (`--warmup`, `--samples`, `--chunk`, `--chains`, `--seed`). It
prints the run ID, the job ID and the log to follow. It asks Slurm for one CPU per chain, with
account `sh30` and 4G per CPU (`TB_ACF_ACCOUNT` and `TB_ACF_MEM_PER_CPU` change them).

`--resume` takes a run back to the draws it was asked for, from its last save, and does
nothing if it has finished. `--extend` adds draws when R-hat says the run needs them.

**Copying a run to a laptop**, to look at it in the notebooks, from the laptop's clone:

```bash
rsync -az m3.massive.org.au:tb_acf/results/cohort_stage/RUN_ID results/cohort_stage/
```

(with your M3 username, `you@m3.massive.org.au`, if it differs from the laptop's, and the
clone's path on M3 if it isn't `~/tb_acf`).

The same runner works on a laptop, with the same naming:

```bash
pixi run python tools/run_cohort_stage.py --warmup 100 --samples 100          # new run ID
pixi run python tools/run_cohort_stage.py --run RUN_ID --resume               # finish it after a crash
pixi run python tools/run_cohort_stage.py --run RUN_ID --extend 100
```

## How it works

- **Jobs.** `tools/m3/launch.sh` makes the run ID and folder, and submits `tools/m3/job.sbatch`,
  which runs `pixi run --frozen python tools/run_cohort_stage.py --run RUN_ID ...` from the
  clone. The runner sets one JAX CPU device per chain before JAX starts, so the chains run in
  parallel on the job's CPUs.
- **The code a job runs is the clone's when the job starts.** Don't `git pull` while a run's
  jobs are queued, or they run the new code under the old run ID.
- **Saving as it goes.** The fit saves the sampler state and every draw after warm-up and after
  every `--chunk` draws (default 50 per chain). Each file is written to a temporary name and
  then renamed, so a job killed mid-write leaves the last complete one. A job killed at its
  walltime loses at most the chunk it was working on (all of warm-up, if it was still warming
  up).

Tested on a laptop with a stand-in for Slurm (a real cohort fit, launched, resumed and
extended). It has not yet run on M3 itself.

## Publishing a fit: how other analyses use a run

`results/` is not committed, so most runs, including sensitivity analyses, stay where they were made or
archived. A run that another analysis depends on is **published** into the `tb_acf` package:

```bash
pixi run python tools/publish_cohort_fit.py RUN_ID --check              # does the present code reproduce it?
pixi run python tools/publish_cohort_fit.py RUN_ID main                 # publish it as "main"
pixi run python tools/publish_cohort_fit.py RUN_ID main --replace       # a new fit under the same name
```

then commit `src/tb_acf/tb_acf/cohort_stage/published/<name>/` and tag. It holds the whole InferenceData
(`posterior.nc`, `sample_stats.nc`), how the run was made (`meta.json`, `settings.json`, `run.json`), `summary.csv`, and
`provenance.json`: the run ID, a fingerprint of each file, and the check. Read it, here or wherever the package is
installed, with `tb_acf.cohort_stage.published.load_published("main")`.

Publishing refuses a run that did not finish, that started with uncommitted changes, or that the present code does not
reproduce. The last compares the model's predictions for the conversion and reversion studies, and the whole model's
density at each chain's last draw, with what the run saved. The tests repeat the first two for every published fit, so a
change to the model that no longer matches the fit published with it fails `pixi run check`. Publishing does not judge convergence:
look at `summary.csv` first.

**So commit before starting any run you may want to use**, on a laptop too: `launch.sh` insists on it, but a run
started directly does not.

## Not covered yet

- **The progression stage on M3.** Its fit is not yet run through `tb_acf.runs`. The same
  pattern applies when it gets long enough to need M3: give its runner `--run`, and `launch.sh` a
  choice of stage.
- **GPUs.** CPUs only. The models are small ODE systems stepped one at a time, so a GPU is
  unlikely to help, and running the chains in parallel on CPUs is where the speed-up comes from.
