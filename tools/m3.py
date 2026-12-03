"""Run fits on M3 (MASSIVE) from this laptop, over ssh.

    pixi run m3 setup                                    # once: clone the repo on M3, check pixi and Slurm
    pixi run m3 launch cohort --time 24:00:00 -- --warmup 1000 --samples 1000 --chains 8
    pixi run m3 launch cohort --time 24:00:00 --resubmit 2 --label long -- --warmup 2000 --samples 2000
    pixi run m3 status [RUN_ID]                          # queued and running jobs; one run's progress
    pixi run m3 resume RUN_ID --time 24:00:00            # finish a run that timed out
    pixi run m3 extend RUN_ID 500 --time 12:00:00        # 500 more draws per chain
    pixi run m3 fetch RUN_ID                             # copy the run folder to results/ here
    pixi run m3 cancel RUN_ID
    pixi run m3 clean                                    # remove worktrees no queued or running job uses

Every command takes --dry-run, which prints the script it would run on M3 instead of running it.

A run is named by its run ID (tb_acf.runs), made here at launch: the UTC time and the short git
commit, so launching needs a clean working tree whose commit is pushed. On M3 each commit runs
from its own git worktree (``<repo>/.worktrees/<commit>``, with its own pixi environment), so a
queued job keeps the code it was launched with whatever is launched after it; every run writes
to ``<repo>/results/<stage>/<run ID>/``. Slurm job IDs are recorded in the run's ``run.json`` and
its log files (``slurm-<job ID>.out``), and job names are ``tb_acf.<run ID>``.

Settings (ssh host, repo path on M3, account) are read from m3.toml (copy m3.example.toml).
See docs/remote-running.md.
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import subprocess
import sys
import tomllib
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
from tb_acf.runs import git_state, is_run_id, new_run_id  # noqa: E402

CONFIG = ROOT / "m3.toml"
JOB_PREFIX = "tb_acf."
# Stage name on the command line -> (folder under results/, runner script)
STAGES = {"cohort": ("cohort_stage", "tools/run_cohort_stage.py")}
DEFAULT_CHAINS = 4  # tools/run_cohort_stage.py's default
q = shlex.quote


@dataclass(frozen=True)
class Config:
    host: str
    repo: str
    account: str = "sh30"
    mem_per_cpu: str = "4G"
    partition: str | None = None
    pixi: str = "pixi"


def load_config(path: Path = CONFIG) -> Config:
    """The M3 settings in m3.toml."""
    if not path.exists():
        sys.exit(f"no {path.name}: copy m3.example.toml to {path.name} and fill it in (docs/remote-running.md)")
    raw = tomllib.loads(path.read_text())
    unknown = set(raw) - set(Config.__dataclass_fields__)
    if unknown:
        sys.exit(f"{path.name}: unknown settings {sorted(unknown)}")
    return Config(**raw)


# --- Remote shell scripts (pure functions, so --dry-run and the tests can show them) ---

def prelude(cfg: Config) -> str:
    """Strict bash, in the repo's clone on M3 (``$REPO``), results in ``$RESULTS``."""
    return "\n".join([
        "set -euo pipefail",
        f"cd ~ && cd {q(cfg.repo)}",
        'REPO="$PWD"',
        'RESULTS="$REPO/results"',
        f"export TB_ACF_PIXI={q(cfg.pixi)}",
        "",
    ])


def find_run(run_id: str) -> str:
    """Set ``$RUN_DIR`` to the run's folder (any stage), or stop."""
    return "\n".join([
        f"RUN_DIR=$(ls -d \"$RESULTS\"/*/{q(run_id)} 2>/dev/null | head -1 || true)",
        f'[ -n "$RUN_DIR" ] || {{ echo "no run {run_id} in $RESULTS" >&2; exit 1; }}',
        "",
    ])


def manifest_field(name: str) -> str:
    """A top-level field of ``$RUN_DIR/run.json`` (written with indent 2), from the shell."""
    return f"sed -n 's/^  \"{name}\": \"\\{{0,1\\}}\\([^\",]*\\)\"\\{{0,1\\}},\\{{0,1\\}}$/\\1/p' \"$RUN_DIR/run.json\" | head -1"


def worktree(commit_var: str = "COMMIT") -> str:
    """Make (if needed) the worktree for ``$COMMIT`` with its pixi environment, and cd into it."""
    return "\n".join([
        f'WT="$REPO/.worktrees/${commit_var}"',
        'if [ ! -d "$WT" ]; then',
        '  git -C "$REPO" fetch -q origin',
        f'  git -C "$REPO" worktree add -q --detach "$WT" "${commit_var}"',
        f'  echo "made worktree .worktrees/${commit_var}"',
        "fi",
        'cd "$WT"',
        'echo "pixi environment for $(git rev-parse --short HEAD) (the first time for a commit takes a few minutes)"',
        '"$TB_ACF_PIXI" install --frozen >&2',
        "",
    ])


def submit(cfg: Config, *, run_id: str, script_expr: str, args: list[str], time: str, chains_expr: str,
           resubmit: int, resume_args: list[str]) -> str:
    """sbatch one job, then ``resubmit`` resume jobs each starting only if the one before did
    not finish (a timeout or a failure); a resume of a finished run does nothing."""
    opts = [f"--account={q(cfg.account)}", f"--time={q(time)}", f'--cpus-per-task="{chains_expr}"',
            f"--mem-per-cpu={q(cfg.mem_per_cpu)}", f"--job-name={q(JOB_PREFIX + run_id)}",
            '--output="$RUN_DIR/slurm-%j.out"', '--export=ALL,TB_ACF_RESULTS="$RESULTS"']
    if cfg.partition:
        opts.append(f"--partition={q(cfg.partition)}")
    sbatch = "sbatch --parsable " + " ".join(opts)
    lines = [f"JOB=$({sbatch} tools/m3/job.sbatch {script_expr} {' '.join(map(q, args))})",
             'echo "submitted job $JOB"']
    for _ in range(resubmit):
        lines += [f"JOB=$({sbatch} --dependency=afternotok:$JOB --kill-on-invalid-dep=yes "
                  f"tools/m3/job.sbatch {script_expr} {' '.join(map(q, resume_args))})",
                  'echo "submitted job $JOB (resume, if the one before stops early)"']
    return "\n".join(lines) + "\n"


def launch_script(cfg: Config, *, stage: str, run_id: str, state: dict, time: str, chains: int,
                  resubmit: int, args: list[str]) -> str:
    """Make the run folder and its run.json, then submit the run (and any resubmissions)."""
    stage_dir, script = STAGES[stage]
    manifest = {"run_id": run_id, "stage": stage_dir, "commit": state["commit"], "branch": state["branch"],
                "chains": chains, "status": "queued",
                "launched": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "slurm": {"account": cfg.account, "time": time, "mem_per_cpu": cfg.mem_per_cpu,
                          "partition": cfg.partition, "resubmit": resubmit},
                "argv": args}
    return (prelude(cfg)
            + f"COMMIT={q(state['commit'])}\n"
            + f'RUN_DIR="$RESULTS"/{q(stage_dir)}/{q(run_id)}\n'
            + '[ ! -e "$RUN_DIR" ] || { echo "$RUN_DIR exists" >&2; exit 1; }\n'
            + worktree()
            + 'mkdir -p "$RUN_DIR"\n'
            + f"printf '%s\\n' {q(json.dumps(manifest, indent=2))} > \"$RUN_DIR/run.json\"\n"
            + submit(cfg, run_id=run_id, script_expr=q(script), args=["--run", run_id, *args], time=time,
                     chains_expr=str(chains), resubmit=resubmit, resume_args=["--run", run_id, "--resume"])
            + f'echo "run {run_id}: $RUN_DIR"\n')


def continue_script(cfg: Config, *, run_id: str, time: str, resubmit: int, args: list[str]) -> str:
    """Resume or extend a run, at the commit it was launched with."""
    return (prelude(cfg) + find_run(run_id)
            + f"COMMIT=$({manifest_field('commit')})\n"
            + f"CHAINS=$({manifest_field('chains')})\n"
            + f"STAGE=$({manifest_field('stage')})\n"
            + '[ -n "$COMMIT" ] && [ -n "$CHAINS" ] || { echo "no commit or chains in $RUN_DIR/run.json" >&2; exit 1; }\n'
            + worktree()
            + "case \"$STAGE\" in\n"
            + "".join(f"  {q(d)}) SCRIPT={q(s)} ;;\n" for d, s in STAGES.values())
            + '  *) echo "unknown stage $STAGE" >&2; exit 1 ;;\nesac\n'
            + submit(cfg, run_id=run_id, script_expr='"$SCRIPT"', args=["--run", run_id, *args], time=time,
                     chains_expr="$CHAINS", resubmit=resubmit, resume_args=["--run", run_id, "--resume"])
            )


def status_script(cfg: Config, run_id: str | None) -> str:
    """This project's queued and running jobs; for one run, its run.json and latest log lines."""
    s = prelude(cfg) + ('squeue -u "$USER" -o "%.10i %.60j %.9T %.11M %.11l %R" '
                        f"| awk 'NR == 1 || index($2, \"{JOB_PREFIX}\") == 1'\n")
    if run_id:
        s += (find_run(run_id) + 'echo; cat "$RUN_DIR/run.json"\n'
              + 'LOG=$(ls -t "$RUN_DIR"/slurm-*.out 2>/dev/null | head -1 || true)\n'
              + 'if [ -n "$LOG" ]; then echo; echo "== $(basename "$LOG") (last 15 lines)"; tail -n 15 "$LOG"; fi\n')
    return s


def cancel_script(cfg: Config, run_id: str) -> str:
    return prelude(cfg) + f'scancel -u "$USER" --name={q(JOB_PREFIX + run_id)}\necho "cancelled jobs of {run_id}"\n'


def clean_script(cfg: Config) -> str:
    """Remove worktrees whose commit no queued or running job of this project uses."""
    return prelude(cfg) + "\n".join([
        # Job names are tb_acf.<run ID>; the run ID's second part is the short commit
        'IN_USE=$(squeue -u "$USER" -h -o "%j" | sed -n "s/^tb_acf\\.[0-9]*T[0-9]*Z-\\([0-9a-f]*\\).*/\\1/p" | sort -u)',
        'for WT in "$REPO"/.worktrees/*/; do',
        '  [ -d "$WT" ] || continue',
        '  C=$(basename "$WT"); KEEP=',
        '  for S in $IN_USE; do case "$C" in "$S"*) KEEP=1 ;; esac; done',
        '  if [ -n "$KEEP" ]; then echo "keeping .worktrees/$C (a job uses it)"',
        '  else git -C "$REPO" worktree remove --force "$WT" && echo "removed .worktrees/$C"; fi',
        "done",
        'git -C "$REPO" worktree prune',
        "",
    ])


def https_url(url: str) -> str:
    """The https form of a GitHub URL (git@github.com:org/repo.git -> https://github.com/org/repo.git):
    the repository is public, so M3 can clone and fetch it over https with no key or token."""
    m = re.match(r"^(?:ssh://)?git@github\.com[:/](.+)$", url)
    return f"https://github.com/{m.group(1)}" if m else url


def setup_script(cfg: Config, origin: str) -> str:
    """Clone the repo on M3 if missing; check git, pixi and Slurm are there."""
    return "\n".join([
        "set -euo pipefail",
        "cd ~",
        f"if [ ! -d {q(cfg.repo)}/.git ]; then git clone {q(origin)} {q(cfg.repo)}; else echo \"repo already at $(cd {q(cfg.repo)} && pwd)\"; fi",
        f"{q(cfg.pixi)} --version",
        "sbatch --version",
        f"sacctmgr -n show assoc user=\"$USER\" format=account | grep -qw {q(cfg.account)} "
        f"&& echo \"account {cfg.account}: ok\" || echo \"warning: you may not be in account {cfg.account}\"",
        "",
    ])


# --- Local side ---

def run_remote(cfg: Config, script: str, *, dry_run: bool, capture: bool = False) -> str:
    """Run ``script`` with bash on M3 (or print it, for --dry-run)."""
    if dry_run:
        print(f"# would run on {cfg.host}:\n{script}")
        return ""
    result = subprocess.run(["ssh", cfg.host, "bash", "-s"], input=script, text=True,
                            capture_output=capture)
    if result.returncode:
        sys.exit(f"failed on {cfg.host}" + (f": {result.stderr.strip()}" if capture else ""))
    return result.stdout if capture else ""


def check_launchable(state: dict) -> None:
    """M3 runs the pushed commit, so local changes would not be in the run: refuse them."""
    if state["dirty"]:
        sys.exit("tracked files have uncommitted changes, which would not be in the run: commit (and push) first")
    if not state["pushed"]:
        sys.exit(f"commit {state['short_commit']} is not on any remote branch, so M3 can't fetch it: push first")


def chains_from(args: list[str]) -> int:
    """The --chains the runner will get (one CPU per chain)."""
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--chains", type=int, default=DEFAULT_CHAINS)
    return ap.parse_known_args(args)[0].chains


def parse_args(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    """The m3 command and its options; anything after ``--`` goes to the runner script."""
    passthrough: list[str] = []
    if "--" in argv:
        i = argv.index("--")
        argv, passthrough = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="print the script for M3 instead of running it")
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("setup", help="clone the repo on M3 if missing; check pixi and Slurm")
    p = sub.add_parser("launch", help="start a new run (runner options after --)")
    p.add_argument("stage", choices=sorted(STAGES))
    p.add_argument("--label", help="optional suffix for the run ID")
    for name in ("resume", "extend"):
        c = sub.add_parser(name, help="finish a run that stopped early" if name == "resume" else "N more draws per chain")
        c.add_argument("run_id")
        if name == "extend":
            c.add_argument("n", type=int)
    for c in (p, sub.choices["resume"], sub.choices["extend"]):
        c.add_argument("--time", required=True, help="Slurm walltime per job, e.g. 24:00:00")
        c.add_argument("--resubmit", type=int, default=0, metavar="N",
                       help="queue N resume jobs, each starting only if the one before stops early")
    s = sub.add_parser("status", help="queued and running jobs; one run's run.json and log")
    s.add_argument("run_id", nargs="?")
    for name in ("fetch", "cancel"):
        sub.add_parser(name).add_argument("run_id")
    sub.add_parser("clean", help="remove worktrees no queued or running job uses")
    args = ap.parse_args(argv)
    if passthrough and args.command != "launch":
        ap.error("options after -- are for launch only")
    if getattr(args, "run_id", None) and not is_run_id(args.run_id):
        ap.error(f"{args.run_id!r} is not a run ID (like 20261203T041512Z-e3f2e3a)")
    return args, passthrough


def main(argv: list[str] | None = None) -> None:
    args, passthrough = parse_args(sys.argv[1:] if argv is None else argv)
    cfg = load_config()
    dry = args.dry_run
    if args.command == "setup":
        origin = subprocess.run(["git", "remote", "get-url", "origin"], capture_output=True, text=True,
                                cwd=ROOT).stdout.strip()
        run_remote(cfg, setup_script(cfg, https_url(origin)), dry_run=dry)
    elif args.command == "launch":
        if any(a in passthrough for a in ("--run", "--out", "--resume", "--extend", "--summarise", "--label")):
            sys.exit("give the runner only fit settings after --: m3 names the run (use launch --label for a suffix)")
        state = git_state(ROOT)
        if not dry:
            check_launchable(state)
        run_id = new_run_id(state["short_commit"], args.label)
        run_remote(cfg, launch_script(cfg, stage=args.stage, run_id=run_id, state=state, time=args.time,
                                      chains=chains_from(passthrough), resubmit=args.resubmit, args=passthrough),
                   dry_run=dry)
        if not dry:
            print(f"\nrun ID: {run_id}\n  pixi run m3 status {run_id}\n  pixi run m3 fetch {run_id}")
    elif args.command in ("resume", "extend"):
        extra = ["--resume"] if args.command == "resume" else ["--extend", str(args.n)]
        run_remote(cfg, continue_script(cfg, run_id=args.run_id, time=args.time, resubmit=args.resubmit,
                                        args=extra), dry_run=dry)
    elif args.command == "status":
        run_remote(cfg, status_script(cfg, args.run_id), dry_run=dry)
    elif args.command == "cancel":
        run_remote(cfg, cancel_script(cfg, args.run_id), dry_run=dry)
    elif args.command == "clean":
        run_remote(cfg, clean_script(cfg), dry_run=dry)
    elif args.command == "fetch":
        remote = run_remote(cfg, prelude(cfg) + find_run(args.run_id) + 'echo "$RUN_DIR"\n', dry_run=dry,
                            capture=True).strip()
        if dry:
            return
        local = ROOT / "results" / Path(remote).parent.name / args.run_id
        local.mkdir(parents=True, exist_ok=True)
        cmd = ["rsync", "-az", f"{cfg.host}:{remote}/", f"{local}/"]
        print(" ".join(map(q, cmd)))
        if subprocess.run(cmd).returncode:
            sys.exit("rsync failed")
        print(f"fetched to {local.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
