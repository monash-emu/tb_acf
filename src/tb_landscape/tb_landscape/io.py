"""Saving calibration results to disk."""

from __future__ import annotations

from pathlib import Path


def save_idata(idata, out: Path) -> dict:
    """Write each InferenceData group to ``out/<group>.nc``; return the groups' attributes.

    The environment has no netCDF4/h5netcdf, so groups are written as NetCDF3 via scipy.
    NetCDF3 can't hold bool arrays or string attributes: bools become int8, and the
    attributes (arviz creation time, library versions) are dropped from the files and
    returned instead, for the caller to keep. Reload with ``xr.open_dataset(out / "posterior.nc")``.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    group_attrs = {}
    for group in idata.children:
        ds = idata[group].to_dataset()
        group_attrs[group] = {k: str(v) for k, v in ds.attrs.items()}
        ds = ds.assign({k: v.astype("int8") for k, v in ds.data_vars.items() if v.dtype == bool})
        ds.attrs = {}
        for v in ds.variables.values():
            v.attrs = {}
        ds.to_netcdf(out / f"{group}.nc", engine="scipy")
    return group_attrs


def log(*args) -> None:
    """Print and flush at once, so progress shows in logs of long runs."""
    print(*args, flush=True)
