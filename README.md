# tb_acf

Natural history of tuberculosis from infection to outcome, with
[summer4](https://github.com/monash-emu/summer4) compartmental models calibrated in two stages.

This branch is the natural history stage (the cohort stage and the progression stage); the
simulation stage and active case-finding are on `main`, for later. See
[`docs/natural-history-stage.md`](docs/natural-history-stage.md).

## The method, and where it lives

Untreated active TB is a drift-diffusion **landscape** on a grid of pulmonary focus (extrapulmonary to
airway) by extent of pathology (minimal to far advanced); see
[`docs/active-tb-landscape.md`](docs/active-tb-landscape.md).

| Step | What it does | Code | Notebook |
|---|---|---|---|
| Landscape | The active-TB grid and its movements, healing and death | `tb_acf.active_course` | [`01-ActiveLandscape`](notebooks/01-ActiveLandscape.ipynb) |
| Cohort data | The historical cohorts of untreated TB (Ragonnet et al.) | `tb_acf.cohort_stage.data` | [`02-HistoricalCohorts`](notebooks/02-HistoricalCohorts.ipynb) |
| **Cohort stage** | Fits the landscape to the cohorts' cumulative deaths; each cohort's drift towards far-advanced disease is drawn from a between-cohort distribution | `tb_acf.cohort_stage` | [`03-CohortStage`](notebooks/03-CohortStage.ipynb) |
| Contact cohorts | Progression after infection in contacts (Trauer 2016, Sloot 2014, Reichler 2018) | `tb_acf.latency_data` | [`04-LatencyCohorts`](notebooks/04-LatencyCohorts.ipynb) |
| **Progression stage** | Fits progression from infection to the contact cohorts' diagnoses (Trauer and Sloot for now), through the landscape and detection in contacts | `tb_acf.progression_stage` | [`05-ProgressionStage`](notebooks/05-ProgressionStage.ipynb) |
| Natural history | The untreated course of a newly infected person, from infection to outcome, from the two stages together | `tb_acf.natural_history` | [`05-ProgressionStage`](notebooks/05-ProgressionStage.ipynb) |

Every parameter (meaning, units, value, source) is defined once in `tb_acf.parameters`.

## Running

```bash
pixi install
pixi run python tools/run_cohort_stage.py --warmup 200 --samples 200 --out results/cohort_stage/nuts_200x200   # about 4 hours
pixi run check            # tests, then every notebook headless
```

Open notebooks with the `default` environment's kernel (`.pixi/envs/default/bin/python`). Works on macOS
(Apple silicon) and Linux. Clear outputs before committing (`pixi run clear-notebooks`).

## Coding agents and summer4

[`AGENTS.md`](AGENTS.md) is the entry point for coding agents and people new to summer4: the layout,
conventions, and [`docs/summer4-guide.md`](docs/summer4-guide.md), a tested guide to the pinned summer4
version. `pixi run api NAME` shows the installed summer4's documentation for any name.
