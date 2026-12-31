# Agent instructions

This is a compartmental-modelling project built on
[summer4](https://github.com/monash-emu/summer4), a JAX library for epidemic models. It
started from `monash-emu/summer4template`. These instructions are for any coding agent
(Claude Code, Codex, Cursor, Copilot, Gemini, ...) and for people new to summer4.

## Before you write any summer4 code

You probably do not know summer4: it is new, and it is **not** summer2 or summer3 with a
new name. Its API is different, and guessing from those, or from summer4's own `main`
branch, will produce code that does not run against the pinned version. This project has
no copy of summer4's repository; everything you need is here or in the installed package.
summer4's documentation site, <https://monash-emu.github.io/summer4/>, is useful with web
access, but it documents summer4's latest `main`, which may be ahead of the pin.

1. Read [`docs/summer4-guide.md`](docs/summer4-guide.md). It covers the whole workflow
   (compartments, flows, infection, running, results, calibration) for exactly the pinned
   version, every snippet in it is tested, and section 10 lists the mistakes people make.
2. Read this project's models: [`src/tb_acf/tb_acf/cohort_stage/model.py`](src/tb_acf/tb_acf/cohort_stage/model.py)
   (the cohort model, built on the landscape in `active_course.py`) and
   [`src/tb_acf/tb_acf/progression_stage/model.py`](src/tb_acf/tb_acf/progression_stage/model.py) (progression
   from infection), and [`notebooks/03-CohortStage.ipynb`](notebooks/03-CohortStage.ipynb), where the
   cohort model is run and calibrated. This branch is the natural history stage;
   [`docs/natural-history-stage.md`](docs/natural-history-stage.md) says what it contains and what was
   moved out.
3. Look up anything else in the installed package rather than guessing:

   ```bash
   pixi run api                      # every public name, with a one-line summary
   pixi run api ForceOfInfection     # signature, docstring, methods, source location
   pixi run api Output.rolling       # one method
   pixi run api --search mixing      # search names and docstrings
   pixi run api --source Output.at   # read the implementation
   pixi run api --where              # installed version, commit, path
   ```

## Environment

Everything runs through [pixi](https://pixi.sh). Do not use `pip install`, a system
Python, or a separate virtualenv.

| Task | Command |
|---|---|
| Install or refresh the environment | `pixi install` |
| Run a script | `pixi run python path/to/script.py` |
| Check everything (tests, then every notebook headless) | `pixi run check` |
| Tests only (fast) | `pixi run check --quick` (or `pixi run python -m pytest tests`) |
| Clear notebook outputs before committing | `pixi run clear-notebooks` |
| Look up summer4 | `pixi run api ...` |

Supported platforms: macOS on Apple silicon (`osx-arm64`) and Linux (`linux-64`).
Notebooks use the environment's kernel, `.pixi/envs/default/bin/python`.

## Layout

| Path | What goes there |
|---|---|
| `notebooks/` | Narrated runs, in the order of the method: `01-ActiveLandscape`, `02-HistoricalCohorts`, `03-CohortStage`, `04-LatencyCohorts` (the raw latency cohort data, Trauer, Sloot and Reichler, before modelling), then `05-ProgressionStage` (the progression stage's fit, and natural history from infection to outcome). They import from the package and define no models. Committed **without outputs**. |
| `src/tb_acf/tb_acf/` | The method, installed in editable mode (`import tb_acf`). The outer `src/tb_acf/` holds its `pyproject.toml`. |
| `  parameters.py` | Every parameter, defined once: meaning, units, fixed value or estimated, source. |
| `  active_course.py` | The active-TB landscape (focus x extent grid), shared by both stages. |
| `  latency_data.py` | The contact cohorts for the progression stage (Trauer 2016, Sloot 2014, Reichler 2018): sources, published totals, loaders. |
| `  cohort_stage/` | Cohort stage: the cohort data, the studies of conversion from C to O and of reversion (`conversion.py`), cohort model, hierarchical likelihood, fit, and where the fit is saved. |
| `  progression_stage/` | Progression stage: the progression cohort model (infection states, the landscape, detection in contact cohorts), its likelihood, and the fit (`fit.py`: sources, priors, NUTS; `docs/progression-stage.md`). |
| `  natural_history.py` | Natural history from infection to outcome: the untreated course of a newly infected person, from the two stages together. |
| `  detection.py` | How detection depends on extent on the landscape (used for detection in contact cohorts). |
| `  cohort_stage/published/` | Cohort-stage fits that other analyses use, whole and committed (`published.py`, `tools/publish_cohort_fit.py`; `docs/remote-running.md`). Never edit by hand. |
| `  runs.py` | Run IDs (UTC launch time and short commit) and each run's `run.json`; the `latest` finished run. |
| `  io.py`, `inspect.py`, `plotting.py` | Numerical plumbing and utilities (lighter documentation). |
| `tests/` | pytest tests, run by `pixi run check`. `test_regression.py` checks the code against reference values recorded before the restructure (`tests/golden/`); `test_summer4_guide.py` keeps the guide honest. |
| `docs/` | `summer4-guide.md` (the summer4 reference for the pinned version), `active-tb-landscape.md` (the landscape's design), `natural-history-stage.md` (the natural history stage's scope and plan, and what is left to the simulation stage), `case-detection.md` (passive detection and ACF on the landscape; the extent form is used in the progression stage, the rest is for the simulation stage), `progression-from-infection-data.md` (which cohorts inform progression from infection, and why), `progression-from-infection-structure.md` (the structure of progression from infection), `progression-stage.md` (the progression stage's method, draft), `remote-running.md` (run IDs, and fits on M3). |
| `tools/` | `run_cohort_stage.py` (the cohort stage from the command line), `m3/launch.sh` and `m3/job.sbatch` (fits on M3), `download_ragonnet_mortality.py` (`pixi run download-mortality`), `extract_latency_cohorts.py` (`pixi run extract-latency`), `summer4_api.py` (`pixi run api`), `check.py`, `clear_notebooks.py`. |
| `data/` | Input data, each file stamped with the UTC time it was fetched; code reads the newest. Ragonnet cohorts (`pixi run extract-cohorts`), the life tables and TB mortality Ragonnet et al. used for the cohorts' background mortality (`pixi run download-mortality`) and the latency cohorts (`pixi run extract-latency`, from the papers' PDFs in `data/sources/`, which is gitignored: the PDFs are copyrighted, and each is pinned by a fingerprint of the page read, in `latency_data.SOURCES`). |
| `results/` | Fit outputs (not committed), one folder per run: `results/<stage>/<run ID>/`, the ID made at launch (`tb_acf.runs`, `docs/remote-running.md`). Notebook 03 reads the newest finished cohort-stage run on the 6 x 6 grid, or the one in `$TB_ACF_COHORT_RUN` (see `tools/run_cohort_stage.py`). |

**Documentation tiers.** Anything epidemiological or algorithmic (model structure, parameters,
priors, likelihoods, hierarchical links, the calibration steps) gets a docstring that says what it
represents, its units, and the equation or doc section it implements; variables are named or
defined where they are introduced. Utilities and numerical plumbing need only a line saying what
they do.

## Working conventions

- **Verify by running.** After a change, run `pixi run check`; it must pass before you say
  the work is done. For a quick look at a model, write a short script and
  `pixi run python` it rather than reasoning about what summer4 will do.
- **Keep model code importable.** When a model grows past a notebook cell or two, move
  its construction into a function in `src/tb_acf/tb_acf/` (for example
  `build_model() -> FlowModel` in `model.py`) and add a test in `tests/` that compiles
  and runs it.
- **Check results, not just that code runs.** Code that runs can still be wrong:
  - list every flow's edges (`compiled.edges(name)`) and check each source and
    destination; a selector that names a property on only one side fans out silently
    (guide pitfall 1), and population conservation will not catch it;
  - check the first saved value of a flow equals rate × source stock;
  - check population is conserved, or changes by exactly births minus deaths;
  - check units (model time is usually days);
  - calibration: R-hat below 1.05 while developing, ≤ 1.01 for results you report.
- **Write claims after measuring.** Captions, "what to check" text and summaries quote
  numbers from the run, written after it, not expectations written before.
- **Do not change the summer4 pin** in `pixi.toml` unless asked. If you are asked:
  change `tag` (or `rev`), run `pixi update summer4`, update the version named at the top of
  `docs/summer4-guide.md` and anything the new release changed (its notes are at
  https://github.com/monash-emu/summer4/releases), then `pixi run check`.
- Clear notebook outputs (`pixi run clear-notebooks`) before committing.

## Troubleshooting

- **`ModuleNotFoundError` for `tb_acf` only in Jupyter**: the notebook kernel is
  not this project's environment (it can happen after moving or copying `.pixi/`). Select
  the kernel at `.pixi/envs/default/bin/python`, or re-register it with
  `pixi run python -m ipykernel install --prefix .pixi/envs/default --name python3`.
  `pixi run check` always uses this project's interpreter.
- **A summer4 call fails with an unexpected argument**: you are probably using a newer or
  older API. `pixi run api NAME` shows the installed signature.

## Task-specific help

[`.claude/skills/summer4-model/SKILL.md`](.claude/skills/summer4-model/SKILL.md) is a
step-by-step checklist for building or changing a model. Claude Code loads it as a skill;
other agents can read it directly.
