# tb_landscape

The natural history of untreated active TB, estimated from historical cohorts of (essentially) adults, with
[summer4](https://github.com/monash-emu/summer4) compartmental models.

Progression from infection to active TB is a separate analysis, [tb_progression](https://github.com/monash-emu/tb_progression), which
installs this package and takes its model and its published fit as given. A population model with active case-finding
(the simulation stage) is left for later; its code is at the tag `simulation-stage`. This repository and package
were called `tb_acf` until January 2027, and its tags up to `cohort-v0.1` use that name.
The landscape stage was called the cohort stage until then, and is in tags up to `cohort-v0.2`.

## The method, and where it lives

Untreated active TB is a drift-diffusion **landscape** on a grid of pulmonary focus (furthest from to
closest to the airways) by extent of pathology (minimal to far advanced); see
[`docs/active-tb-landscape.md`](docs/active-tb-landscape.md).

| Step | What it does | Code | Notebook |
|---|---|---|---|
| Landscape | The active-TB grid and its movements, healing and death | `tb_landscape.active_course` | [`01-ActiveLandscape`](notebooks/01-ActiveLandscape.ipynb) |
| Cohort data | The historical cohorts of untreated TB (Ragonnet et al.) | `tb_landscape.landscape_stage.data` | [`02-HistoricalCohorts`](notebooks/02-HistoricalCohorts.ipynb) |
| **Landscape stage** | Fits the landscape to the cohorts' cumulative deaths; each cohort's drift towards far-advanced disease is drawn from a between-cohort distribution | `tb_landscape.landscape_stage` | [`03-LandscapeStage`](notebooks/03-LandscapeStage.ipynb) |

Every parameter (meaning, units, value, source) is defined once in `tb_landscape.parameters`.

## Running

```bash
pixi install
pixi run python tools/run_landscape_stage.py --warmup 200 --samples 200   # hours; see docs/remote-running.md
pixi run check            # tests, then every notebook headless
```

Open notebooks with the `default` environment's kernel (`.pixi/envs/default/bin/python`). Works on macOS
(Apple silicon) and Linux. Clear outputs before committing (`pixi run clear-notebooks`).

## Coding agents and summer4

[`AGENTS.md`](AGENTS.md) is the entry point for coding agents and people new to summer4: the layout,
conventions, and [`docs/summer4-guide.md`](docs/summer4-guide.md), a tested guide to the pinned summer4
version. `pixi run api NAME` shows the installed summer4's documentation for any name.
