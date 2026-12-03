# tb_acf

Natural history and active case finding for tuberculosis, with
[summer4](https://github.com/monash-emu/summer4) compartmental models calibrated in two stages.

## The method, and where it lives

Untreated active TB is a drift-diffusion **landscape** on a grid of pulmonary focus (extrapulmonary to
airway) by extent of pathology (minimal to far advanced); see
[`docs/active-tb-landscape.md`](docs/active-tb-landscape.md).

| Step | What it does | Code | Notebook |
|---|---|---|---|
| Landscape | The active-TB grid and its movements, healing and death | `tb_acf.active_course` | [`01-ActiveLandscape`](notebooks/01-ActiveLandscape.ipynb) |
| Cohort data | The historical cohorts of untreated TB (Ragonnet et al.) | `tb_acf.cohort_stage.data` | [`02-HistoricalCohorts`](notebooks/02-HistoricalCohorts.ipynb) |
| **Stage 1** | Fits the landscape to the cohorts' cumulative deaths; each cohort's drift towards far-advanced disease is drawn from a between-cohort distribution | `tb_acf.cohort_stage` | [`03-CohortStage`](notebooks/03-CohortStage.ipynb) |
| **Stage 2** | Fits the population model (transmission, latency, the landscape) to each setting's data, with natural history linked to Stage 1 | `tb_acf.sim_stage` | [`04-SimStage`](notebooks/04-SimStage.ipynb) |
| Calibration | Mode (Latin hypercube, Newton), Laplace metric, NUTS | `tb_acf.calibration` | [`04-SimStage`](notebooks/04-SimStage.ipynb) |
| Age structure | Age groups 0–4, 5–14, 15+ in the population model, with ageing and births; checked against the model without age | `tb_acf.sim_stage.model` | [`05-AgeStructure`](notebooks/05-AgeStructure.ipynb) |

Every parameter (meaning, units, value, source) is defined once in `tb_acf.parameters`. Stage 2
currently runs on three synthetic settings (`tb_acf.sim_stage.demo`); real settings come next.

## Running

```bash
pixi install
pixi run python tools/run_cohort_stage.py --warmup 200 --samples 200   # about 4 hours; results/cohort_stage/<run ID>/
pixi run python tools/run_sim_stage.py all --config dev
pixi run check            # tests, then every notebook headless
```

Long fits run on M3 (MASSIVE) from a laptop over ssh: `pixi run m3 launch cohort --time 24:00:00 -- --warmup 1000
--samples 1000 --chains 8`, then `pixi run m3 fetch RUN_ID`. See [docs/remote-running.md](docs/remote-running.md).

Open notebooks with the `default` environment's kernel (`.pixi/envs/default/bin/python`). Works on macOS
(Apple silicon) and Linux. Clear outputs before committing (`pixi run clear-notebooks`).

## Coding agents and summer4

[`AGENTS.md`](AGENTS.md) is the entry point for coding agents and people new to summer4: the layout,
conventions, and [`docs/summer4-guide.md`](docs/summer4-guide.md), a tested guide to the pinned summer4
version. `pixi run api NAME` shows the installed summer4's documentation for any name.
