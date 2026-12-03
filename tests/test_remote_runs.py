"""Run IDs and manifests (tb_acf.runs), and the scripts tools/m3.py would run on M3."""

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

from tb_acf.runs import is_run_id, latest_finished, new_run_id, read_manifest, record_job, run_path, update_manifest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import m3  # noqa: E402

CFG = m3.Config(host="m3", repo="tb_acf", partition="comp")
STATE = {"commit": "a" * 40, "short_commit": "a" * 7, "branch": "main", "dirty": False, "pushed": True}


def test_run_id_form_and_order():
    early = new_run_id("e3f2e3a", when=datetime(2026, 12, 3, 4, 15, 12, tzinfo=timezone.utc))
    late = new_run_id("0123abc", label="long", when=datetime(2026, 12, 3, 4, 15, 13, tzinfo=timezone.utc))
    assert early == "20261203T041512Z-e3f2e3a" and late == "20261203T041513Z-0123abc-long"
    assert sorted([late, early]) == [early, late]  # IDs sort by launch time
    assert is_run_id(early) and is_run_id(late) and not is_run_id("dev_100x100")
    with pytest.raises(ValueError):
        new_run_id("e3f2e3a", label="has space")


def test_manifest_and_latest_finished(tmp_path):
    stage = tmp_path / "cohort_stage"
    for name, status in [("20261201T000000Z-aaaaaaa", "finished"), ("20261202T000000Z-bbbbbbb", "finished"),
                         ("20261203T000000Z-ccccccc", "running"), ("zz_hand_named", "finished")]:
        update_manifest(stage / name, run_id=name, status=status)
    record_job(stage / "20261202T000000Z-bbbbbbb", {"slurm_job_id": "1"})
    record_job(stage / "20261202T000000Z-bbbbbbb", {"slurm_job_id": "2"})
    m = read_manifest(stage / "20261202T000000Z-bbbbbbb")
    assert [j["slurm_job_id"] for j in m["jobs"]] == ["1", "2"] and m["status"] == "finished"
    # newest *finished* run with a run ID: not the running one, not the hand-named folder
    assert latest_finished("cohort_stage", tmp_path).name == "20261202T000000Z-bbbbbbb"
    assert run_path("cohort_stage", "latest", tmp_path) == stage / "20261202T000000Z-bbbbbbb"
    assert run_path("cohort_stage", "dev_100x100", tmp_path) == stage / "dev_100x100"
    assert not run_path("other_stage", "latest", tmp_path).exists()


def _bash_ok(script: str) -> bool:
    return subprocess.run(["bash", "-n"], input=script, text=True).returncode == 0


def test_launch_script(tmp_path):
    s = m3.launch_script(CFG, stage="cohort", run_id="20261203T041512Z-aaaaaaa", state=STATE, time="24:00:00",
                         chains=8, resubmit=2, args=["--warmup", "1000", "--chains", "8"])
    assert _bash_ok(s)
    assert s.count("sbatch --parsable") == 3 and s.count("--dependency=afternotok:$JOB") == 2
    assert "--cpus-per-task=\"8\"" in s and "--account=sh30" in s and "--partition=comp" in s
    assert "--job-name=tb_acf.20261203T041512Z-aaaaaaa" in s
    assert "--run 20261203T041512Z-aaaaaaa --warmup 1000 --chains 8" in s
    assert s.count("--run 20261203T041512Z-aaaaaaa --resume") == 2
    # the run.json it writes is valid JSON, and the shell can read its fields back
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    manifest = s.split("printf '%s\\n' '", 1)[1].split("' > \"$RUN_DIR/run.json\"", 1)[0]  # no ' in the JSON
    (run_dir / "run.json").write_text(manifest + "\n")
    assert json.loads((run_dir / "run.json").read_text())["chains"] == 8
    for field, want in [("commit", "a" * 40), ("chains", "8"), ("stage", "cohort_stage")]:
        got = subprocess.run(["bash", "-c", f'RUN_DIR={run_dir}; {m3.manifest_field(field)}'],
                             capture_output=True, text=True).stdout.strip()
        assert got == want, field


@pytest.mark.parametrize("script", [
    m3.continue_script(CFG, run_id="20261203T041512Z-aaaaaaa", time="1:00:00", resubmit=1, args=["--resume"]),
    m3.continue_script(CFG, run_id="20261203T041512Z-aaaaaaa", time="1:00:00", resubmit=0, args=["--extend", "50"]),
    m3.status_script(CFG, "20261203T041512Z-aaaaaaa"), m3.status_script(CFG, None),
    m3.cancel_script(CFG, "20261203T041512Z-aaaaaaa"), m3.clean_script(CFG), m3.setup_script(CFG, "git@x:y.git"),
])
def test_remote_scripts_parse(script):
    assert _bash_ok(script)


def test_launch_refuses_local_changes_and_runner_naming():
    with pytest.raises(SystemExit):
        m3.check_launchable({**STATE, "dirty": True})
    with pytest.raises(SystemExit):
        m3.check_launchable({**STATE, "pushed": False})
    m3.check_launchable(STATE)
    assert m3.chains_from(["--warmup", "10", "--chains", "8"]) == 8 and m3.chains_from([]) == m3.DEFAULT_CHAINS
    with pytest.raises(SystemExit):  # run IDs only
        m3.parse_args(["fetch", "dev_100x100"])


def test_m3_clones_over_https():
    assert m3.https_url("git@github.com:monash-emu/tb_acf.git") == "https://github.com/monash-emu/tb_acf.git"
    assert m3.https_url("ssh://git@github.com/monash-emu/tb_acf.git") == "https://github.com/monash-emu/tb_acf.git"
    assert m3.https_url("https://github.com/monash-emu/tb_acf.git") == "https://github.com/monash-emu/tb_acf.git"
