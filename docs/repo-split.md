# Splitting the repository: plan and progress

Temporary; delete when the split is finished. Decided 31 December 2026: the cohort stage and the
progression stage become two papers in two repositories. The cohort stage stays here (`tb_acf`); the
progression stage moves to `monash-emu/tb_progression`. They meet at one point: the cohort stage hands
over its model and its fit. The dependency is one-way: no cohort-stage code imports the progression stage.

## What goes where

| Stays in `tb_acf` | Moves to `tb_progression` |
|---|---|
| `active_course.py`, `parameters.py`, `cohort_stage/` | `progression_stage/`, `latency_data.py`, `natural_history.py`, `detection.py` |
| Notebooks 01-03 | Notebooks 04-05 |
| Ragonnet data and its tools | Contact cohort data, `tools/extract_latency_cohorts.py` |
| `active-tb-landscape.md`, `cohort-stage.md` | `progression-*.md`, `case-detection.md` |

- To divide: `TASKS.md`, `AGENTS.md`, `README.md`, `natural-history-stage.md`.
- To copy to both: `summer4-guide.md`, its test, and the general tools (`check.py`, `clear_notebooks.py`, `summer4_api.py`).
- Tests go with the code they test.

## Steps

- [x] 1. Push `split-diffusion`; tag `origin/main` as `simulation-stage`, which keeps the simulation stage.
- [x] 2. Create and clone `tb_progression` (it holds one commit, a licence).
- [x] 3. Prepare `tb_acf`, on a new branch:
  - (done) the handover: the accepted 4 x 4 run (`20261230T103316Z-9fd3870-4x4_reversion`), whole, published in the
    package as `main` (`tb_acf.cohort_stage.published`; `docs/remote-running.md`). Replaced under a new tag after the
    long runs;
  - (done) reference values of the progression likelihood at fixed parameter values, for step 5:
    `tests/golden/progression_reference.json`, checked by `tests/test_progression_reference.py`;
  - `pixi run check`, then tag: `cohort-v0.1`.
- [x] 4. Fill `tb_progression`: merge in `tb_acf`'s full history (unrelated histories, no force push), remove the
  cohort parts, rename the package to `tb_progression`, and depend on `tb_acf` at the tag of step 3.
- [x] 5. Check it: tests and notebooks pass, and the likelihood matches step 3's reference values (done 1 January 2027). Moving to the
  accepted fit is a separate, later commit.
- [ ] 6. Only then, remove the progression stage from `tb_acf`, and update its docs. `tb_progression` still reads
  `progression_rate` and `containment_rate` from `parameters.py` and `Prior` from `cohort_stage/fit.py`, at its tag; it must
  define the first two itself before it moves to a tag without them (its TASKS S3).

## Things to watch

- `runs.py` and the data loaders find `data/` and `results/` relative to their own file. In an installed copy of
  `tb_acf` those folders are not there, so the handover file must be package data, and `tb_progression` needs its own
  run handling.
- `progression_stage/fit.py` imports `Prior` from `cohort_stage/fit.py`: copy it or move it somewhere shared.
- The landscape values in `parameters.py`, and `extent_drift_open` in `progression_stage/model.py`, predate the accepted fit.
- The progression stage must use the grid of the fit it is given.
- Both repositories need the same summer4 and JAX pins.

## Open

- Licence: both name monash-emu, James Trauer and David Shipman. Whether to name monash-emu alone is for David Shipman to agree.
- Whether to rename `tb_acf`, after the split.
