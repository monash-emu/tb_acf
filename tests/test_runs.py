"""Run IDs and manifests (tb_landscape.runs), and the M3 launch script."""

import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pytest

from tb_landscape.runs import is_run_id, latest_finished, new_run_id, read_manifest, record_job, run_path, update_manifest

ROOT = Path(__file__).resolve().parents[1]


def test_run_id_form_and_order():
    early = new_run_id("e3f2e3a", when=datetime(2026, 12, 3, 4, 15, 12, tzinfo=timezone.utc))
    late = new_run_id("0123abc", label="long", when=datetime(2026, 12, 3, 4, 15, 13, tzinfo=timezone.utc))
    assert early == "20261203T041512Z-e3f2e3a" and late == "20261203T041513Z-0123abc-long"
    assert sorted([late, early]) == [early, late]  # IDs sort by launch time
    assert is_run_id(early) and is_run_id(late) and not is_run_id("dev_100x100")
    with pytest.raises(ValueError):
        new_run_id("e3f2e3a", label="has space")


def test_manifest_and_latest_finished(tmp_path):
    stage = tmp_path / "landscape_stage"
    for name, status in [("20261201T000000Z-aaaaaaa", "finished"), ("20261202T000000Z-bbbbbbb", "finished"),
                         ("20261203T000000Z-ccccccc", "running"), ("zz_hand_named", "finished")]:
        update_manifest(stage / name, run_id=name, status=status)
    record_job(stage / "20261202T000000Z-bbbbbbb", {"slurm_job_id": "1"})
    record_job(stage / "20261202T000000Z-bbbbbbb", {"slurm_job_id": "2"})
    m = read_manifest(stage / "20261202T000000Z-bbbbbbb")
    assert [j["slurm_job_id"] for j in m["jobs"]] == ["1", "2"] and m["status"] == "finished"
    # newest *finished* run with a run ID: not the running one, not the hand-named folder
    assert latest_finished("landscape_stage", tmp_path).name == "20261202T000000Z-bbbbbbb"
    assert run_path("landscape_stage", "latest", tmp_path) == stage / "20261202T000000Z-bbbbbbb"
    assert run_path("landscape_stage", "dev_100x100", tmp_path) == stage / "dev_100x100"
    assert not run_path("other_stage", "latest", tmp_path).exists()


def test_launch_script_parses():
    """tools/m3/launch.sh is valid bash (it runs only on M3, under Slurm)."""
    assert subprocess.run(["bash", "-n", str(ROOT / "tools" / "m3" / "launch.sh")]).returncode == 0
