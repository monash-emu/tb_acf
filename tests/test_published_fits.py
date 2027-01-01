"""Published landscape-stage fits: complete, unchanged since publication, and matching the present code."""

import json

import pytest

from tb_landscape.landscape_stage.published import (
    FILES, RELATIVE_TOLERANCE, fingerprints, load_published, load_published_meta, publish, published_fits, published_path, reproduce,
)


@pytest.mark.parametrize("name", published_fits())
def test_published_fit_is_whole_and_unchanged(name):
    path, idata, meta = published_path(name), load_published(name), load_published_meta(name)
    assert fingerprints(path) == json.loads((path / "provenance.json").read_text())["sha256"]
    posterior = idata["posterior"]
    assert (posterior.sizes["chain"], posterior.sizes["draw"]) == (meta["n_chains"], meta["n_draws_per_chain"])
    assert posterior["z"].shape[-1] == meta["n_cohorts"]
    assert int(idata["sample_stats"]["diverging"].sum()) == meta["divergences"]


@pytest.mark.parametrize("name", published_fits())
def test_present_code_reproduces_published_fit(name):
    """The model in the package is the one its published fits were made with."""
    differences = reproduce(published_path(name), n_draws=5)
    assert differences and max(differences.values()) <= RELATIVE_TOLERANCE


def _copy_of_main(path):
    path.mkdir()
    for f in FILES:
        (path / f).write_bytes((published_path("main") / f).read_bytes())
    return path


def _edit(path, **fields):
    path.write_text(json.dumps({**json.loads(path.read_text()), **fields}))


def test_publishing_refuses_runs_it_cannot_vouch_for(tmp_path):
    run, to = _copy_of_main(tmp_path / "run"), tmp_path / "published"
    with pytest.raises(ValueError, match="uncommitted changes"):
        publish(run, "x", to=to)
    _edit(run / "run.json", dirty=False, status="running")
    with pytest.raises(ValueError, match="not finished"):
        publish(run, "x", to=to)
    _edit(run / "run.json", status="finished")
    assert publish(run, "x", to=to)["run_id"] == "run"
    with pytest.raises(ValueError, match="already published"):
        publish(run, "x", to=to)


def test_publishing_refuses_a_run_from_another_model(tmp_path):
    """Draws that the present code does not reproduce: here, conversions saved 1% too high."""
    import xarray as xr

    run = _copy_of_main(tmp_path / "run")
    _edit(run / "run.json", dirty=False)
    with xr.open_dataset(run / "posterior.nc", engine="scipy") as ds:
        changed = ds.load().assign(conversion_curve=ds["conversion_curve"] * 1.01)
    changed.to_netcdf(run / "posterior.nc", engine="scipy")
    with pytest.raises(ValueError, match="does not reproduce"):
        publish(run, "x", to=tmp_path / "published")
