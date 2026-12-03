# Running fits on M3, and run IDs

The cohort-stage fit takes hours (100 warm-up and 100 draws on 4 chains took 4.2 hours on a
laptop), so production fits run on M3 (MASSIVE), launched from a laptop over ssh. This page
covers how runs are named, the one-time setup, the commands, and how they work.

## Run IDs: one name per run

Every fit, on M3 or on a laptop, gets one **run ID** when it is launched, and that ID names
everything about it:

```
results/cohort_stage/20261203T041512Z-e3f2e3a/        <- UTC launch time - short git commit
results/cohort_stage/20261203T041512Z-e3f2e3a-long/   <- with an optional label (launch --label long)
```

- **It is made before anything is submitted**, so it is known from the moment of launch.
  Resubmissions, resumes and extensions all keep the same ID.
- **It sorts by launch time and names the code that ran.** On M3, the run uses exactly that
  commit (see [Worktrees](#how-it-works)).
- **Slurm job IDs are recorded, never used as names.** Each job that works on a run (the first,
  resumes, extensions) is added to the `jobs` list in the run's `run.json`, and writes its log
  to `slurm-<job ID>.out` in the run folder. Slurm job names are `tb_acf.<run ID>`.
- **Files inside a run folder have fixed names** (`posterior.nc`, `summary.csv`, ...). The folder
  is the identity, so nothing inside needs a timestamp.

`run.json` holds the run ID, stage, commit, branch, number of chains, Slurm settings, the
runner's arguments, `status` (`queued`, `running`, `finished`, `failed`), and the jobs. A job
killed at its walltime has no chance to write anything, so its status stays `running`; `m3
status` shows what Slurm says.

Run IDs are made by `tb_acf.runs` (`new_run_id`). Folders named by hand before run IDs (such as
`dev_100x100`) still work wherever a run is named, but they are never picked as `latest`.

**Which cohort-stage run the rest of the code reads.** Notebook 03, notebook 04 and Stage 2
read `COHORT_STAGE_RESULTS` (`tb_acf.cohort_stage.summary`): the newest run in
`results/cohort_stage/` whose `run.json` says it finished, or the run named in the environment
variable `TB_ACF_COHORT_RUN`:

```bash
TB_ACF_COHORT_RUN=20261203T041512Z-e3f2e3a pixi run check
```

## One-time setup

1. **ssh without a password prompt.** Running a command must not stop to ask for a password,
   for example with a key and an entry in `~/.ssh/config`:

   ```
   Host m3
       HostName m3.massive.org.au
       User <your M3 username>
   ```

   `ssh m3 hostname` should print a login node's name and nothing else.

2. **pixi on M3**, installed in your home directory (`curl -fsSL https://pixi.sh/install.sh | bash`).
   Non-interactive logins must find it: `ssh m3 pixi --version` should print a version. If it
   doesn't, put the full path (for example `~/.pixi/bin/pixi`) in `m3.toml` as `pixi`.

3. **`m3.toml`.** Copy `m3.example.toml` to `m3.toml` (it is not committed) and set `host` (the
   alias above) and `repo` (where the clone goes on M3, relative to your home directory, or
   absolute). The account defaults to `sh30`. Each commit that runs gets its own pixi
   environment (1.0 GB for this project's environment on a Mac; see [How it works](#how-it-works)), and M3 home directories
   are small, so consider putting the clone in the project's space (an absolute `repo`, such as a
   folder under `sh30`'s project directory) and pixi's package cache there too
   (`export PIXI_CACHE_DIR=...` in `~/.bashrc` on M3).

4. **`pixi run m3 setup`.** Clones the repository on M3 if it isn't there yet, over https (the
   repository is public, so M3 needs no GitHub key or token), and checks pixi, Slurm and the
   account. Don't clone it by hand with your laptop's `git@github.com:` URL: that needs a key on M3.

## Commands

All run on the laptop, from the repository:

| Command | What it does |
|---|---|
| `pixi run m3 launch cohort --time 24:00:00 -- --warmup 1000 --samples 1000 --chains 8` | Start a new cohort-stage run. Everything after `--` goes to `tools/run_cohort_stage.py`. Prints the run ID. |
| `... launch cohort --time 24:00:00 --resubmit 2 -- ...` | Also queue 2 resume jobs. Each one starts only if the job before it stopped early (`afternotok`); otherwise Slurm drops it. |
| `... launch cohort --label long ...` | Add a label to the run ID. |
| `pixi run m3 status` | This project's queued and running jobs. |
| `pixi run m3 status RUN_ID` | Also the run's `run.json` and the last lines of its newest log. |
| `pixi run m3 resume RUN_ID --time 24:00:00` | Finish a run that stopped early: back to the draws it was asked for, from the last save. Does nothing if the run has finished. |
| `pixi run m3 extend RUN_ID 500 --time 12:00:00` | 500 more draws per chain (when R-hat says the run needs them). |
| `pixi run m3 fetch RUN_ID` | Copy the run folder to `results/<stage>/<run ID>/` here (rsync, so fetching again only copies what changed). |
| `pixi run m3 cancel RUN_ID` | Cancel the run's queued and running jobs. |
| `pixi run m3 clean` | Remove worktrees on M3 that no queued or running job uses. |

Every command takes `--dry-run` (before the command: `pixi run m3 --dry-run launch ...`),
which prints the bash script it would run on M3 instead of running it.

Launching needs a clean working tree (no uncommitted changes to tracked files) whose commit is
pushed. M3 runs the pushed commit, so it refuses rather than running code different from the
code you have.

The same runner works locally, with the same naming:

```bash
pixi run python tools/run_cohort_stage.py --warmup 100 --samples 100          # new run ID
pixi run python tools/run_cohort_stage.py --run RUN_ID --resume               # finish it after a crash
pixi run python tools/run_cohort_stage.py --run RUN_ID --extend 100
```

## How it works

- **Over ssh.** Each command builds a short bash script and runs it on M3 with
  `ssh <host> bash -s`. Nothing runs on M3 except through these scripts and the Slurm jobs they
  submit.
- **Worktrees.** On M3, each commit gets its own git worktree, `<repo>/.worktrees/<commit>/`,
  with its own pixi environment (`pixi install --frozen`, a few minutes the first time for a
  commit). A queued job keeps the code it was launched with, whatever is launched after it.
  `m3 clean` removes the worktrees no job uses. All runs write to the main clone's `results/`
  (the job's `TB_ACF_RESULTS`).
- **Resume and extend use the run's own commit** (from its `run.json`), not the one you have
  checked out, so a run is never continued with different code.
- **Jobs.** `tools/m3/job.sbatch` runs the runner with `pixi run --frozen python ...`, with
  one CPU per chain (`--cpus-per-task`) and `mem_per_cpu` from `m3.toml`. The runner sets
  one JAX CPU device per chain before JAX starts, so the chains run in parallel.
- **Saving as it goes.** The fit saves the sampler state and every draw after warm-up and after
  every `--chunk` draws (default 50 per chain). Each file is written to a temporary name and
  then renamed, so a job killed mid-write leaves the last complete one. A job killed at its
  walltime loses at most the chunk it was working on (all of warm-up, if it was still warming
  up).

Tested on a laptop with stand-ins for ssh, Slurm and pixi (a real cohort fit, launched, killed
partway, resumed, extended and fetched). It has not yet run on M3 itself.

## Not covered yet

- **Stage 2 on M3.** `tools/run_sim_stage.py` still names its outputs by hand
  (`results/sim_stage/<config>/`). The same pattern applies when its fits get long enough to need
  M3: add it to `STAGES` in `tools/m3.py` and give its runner `--run`.
- **GPUs.** CPUs only. The models are small ODE systems stepped one at a time, so a GPU is
  unlikely to help, and running the chains in parallel on CPUs is where the speed-up comes from.
  Worth a one-off timing on an M3 GPU node only if posterior runs across many settings become
  the bottleneck.
