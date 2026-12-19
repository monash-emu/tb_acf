# Cohort stage: method

How the natural history of untreated active TB is estimated from the historical cohorts. This is
the method in one place. The code it describes is in `tb_acf.cohort_stage`; the landscape itself
is designed in [`active-tb-landscape.md`](active-tb-landscape.md); the fit is run by
`tools/run_cohort_stage.py` and shown in [`03-CohortStage.ipynb`](../notebooks/03-CohortStage.ipynb).
Values (priors, fixed parameters, thresholds) are defined once, in code, and named here rather
than repeated; the notebook renders them.

## 1. Data

The 60 cohorts of people with untreated TB compiled by Ragonnet et al. (CID 2021), extracted from
their code by `tools/extract_ragonnet_cohorts.py` (`tb_acf.cohort_stage.data.load_cohorts`):

- 41 O and 19 C cohorts (below), using Ragonnet et al.'s classification by sputum smear (the
  four Baart De La Faille "smear unsure" cohorts count as C; TASKS C7);
- for each cohort, the cumulative percentage dead at reported times after diagnosis (whole
  years, up to 31), the cohort size, the years of recruitment and, for 20 cohorts, the age
  distribution.

Deaths are from all causes.

**O and C.** The cohorts are of two kinds. Tiemersma et al. (PLoS ONE 2011) map them to
smear-positive and smear-negative disease; most of the original studies called them "open" and
"closed" TB, by whether bacilli were readily found in the sputum. Here they are **O** and **C**:
the two kinds of cohort, and the two ends of the pulmonary focus axis where they start
(section 3).

## 2. The cohort model

A fixed group of people with untreated active TB and no transmission
(`tb_acf.cohort_stage.model.build_cohort_model`):

- **Active TB** is the focus x extent landscape of `active-tb-landscape.md`: one extrapulmonary
  row and 6 pulmonary focus rows (from the C end, $y = 0$, to the O end, $y = 1$) by 6 extent columns. Drift and diffusion
  move people between adjacent cells with Scharfetter-Gummel rates; they heal out of the first
  extent column to `recovered` and die of TB out of the last. On the pulmonary axis the extent
  drift is $v_x(y) = v_C(1 - y) + v_O\,y$, from $v_C$
  (`extent_drift_closed`, $y = 0$) to $v_O$ (`extent_drift_open`, $y = 1$); the extent
  and focus diffusions are $D_x$ (`extent_diffusion`) and $D_y$ (`focus_diffusion`); and the focus
  drift between pulmonary rows is $v_y = v_F\,x$ (`focus_drift`).
- **Extrapulmonary disease** is its own row, with its own extent drift $v_E$
  (`extent_drift_extrapulmonary`). It exchanges people with the first pulmonary row by focus diffusion
  only. A share `extrapulmonary_share` of new active TB starts there; the rest is spread evenly
  over the pulmonary rows. No cohort was extrapulmonary, so both are fixed here
  (`tb_acf.parameters`); the extrapulmonary row matters to the cohorts only through the starting
  state and the small exchange with the first pulmonary row.
- **Background death** leaves every compartment (active and recovered) at the cohort's own
  fixed rate (section 7).

The pulmonary grid is a numerical resolution of a continuous landscape, not part of the model; 3 x 3
visibly distorts the timing of deaths.

## 3. Where each cohort starts

The cohorts were prevalent cases, recruited by processes we can't reconstruct, so each starts
from the steady-state prevalence of untreated TB that its own natural history produces
(`tb_acf.active_course.occupancy_start`). With constant entry $e$ into the first extent column,
split over the focus rows as above, steady-state prevalence in each active cell is proportional to
the expected time one entrant spends there,

$$\tau = (-Q_A)^{-1} e,$$

where $Q_A$ is the generator restricted to the active cells (moves, healing, TB death and
background death). Every cohort was pulmonary, so prevalence is then restricted to the cohort's
band of the pulmonary axis (never the extrapulmonary row) and normalised to one person:

- O cohorts: $y \ge y_O$ (`OPEN_FOCUS_MIN`);
- C cohorts: $y < y_O$.

The threshold $y_O$ is fixed. The three studies that report both O and C cohorts tie the O share
of pulmonary prevalence above it to their 47-68% O (section 6), which is what anchors the focus
axis. Rows that straddle it count in proportion (`focus_band_weights`). The start is
recomputed for every cohort at every parameter value, because it depends on that cohort's
drifts. O and C cohorts share everything else.

## 4. Each cohort's curve

The cohort model is linear with constant rates, $dy/dt = Q y$, so it is solved exactly
(`CohortLikelihood.curve`): $Q$ is the Jacobian of the model's vector field, and

$$y(t + \Delta t) = e^{Q \Delta t}\, y(t), \qquad \Delta t = \texttt{COHORT\_DT},$$

one matrix exponential and then repeated products. The cumulative proportion dead is
$F(t) = 1 - \sum y(t)$ (one person at the start). This matches the ODE solver to its tolerance,
and its gradient compiles in seconds.

## 5. Between cohorts

Each cohort $i$ has one standardised effect $z_i \sim \text{Normal}(0, 1)$ that moves both of its
drifts, each with its own between-cohort SD (`tb_acf.cohort_stage.fit.hierarchical_model`):

$$v_{O,i} = \bar v_O + \sigma_O\, z_i, \qquad
v_{C,i} = \bar v_C + \sigma_C\, z_i, \qquad \sigma_O, \sigma_C \ge 0.$$

- The two drifts are perfectly positively correlated across cohorts: a cohort whose disease
  advances fast at the O end also does so at the C end. Each cohort's data mostly inform one of
  its drifts (O cohorts start near the O end, C cohorts lower down), so the data cannot
  distinguish this from independent drifts.
  One effect per cohort halves the cohort-level parameters, and constraining both SDs to be
  non-negative removes the sign ambiguity a free loading would have.
- $D_x$, $D_y$, $v_F$ and the overdispersion $\rho$ (section 6) are shared by all cohorts. Cohorts are otherwise
  independent, including cohorts from the same study.

Sites (names in code): $\bar v_O$ `extent_drift_open_mean`, $\sigma_O$
`extent_drift_open_sd`, $\bar v_C$ `extent_drift_closed_mean`, $\sigma_C$
`extent_drift_closed_sd`, $z_i$ `z`; the cohort drifts are the deterministic sites
`extent_drift_open` and `extent_drift_closed`.

## 6. Likelihood

As in Ragonnet et al., the data are the deaths $d_{ik}$ between cohort $i$'s report at $t_k$ and its
previous one (at $t_{k-1}$, or diagnosis), among the $n_{ik}$ alive at the previous one. Both are
reconstructed from the reported cumulative percentages $P$ and the cohort size $N_i$ as Ragonnet et al.
did: $d_{ik} = \text{round}((P_k - P_{k-1}) N_i / 100)$ and $n_{ik} = \text{round}((1 - P_{k-1}/100) N_i)$
(`tb_acf.cohort_stage.data`). Having survived to $t_{k-1}$, the probability of dying by $t_k$ is

$$p_{ik} = \frac{F_i(t_k) - F_i(t_{k-1})}{1 - F_i(t_{k-1})},$$

and (`CohortLikelihood.cohort_loglik`)

$$d_{ik} \sim \text{BetaBinomial}\big(n_{ik},\ p_{ik},\ \rho\big), \qquad
\text{mean } n_{ik} p_{ik}, \quad \text{variance } n_{ik} p_{ik} (1 - p_{ik}) \big(1 + (n_{ik} - 1)\rho\big),$$

independently over cohorts and intervals given the curves (shape parameters
$p_{ik}(1 - \rho)/\rho$ and $(1 - p_{ik})(1 - \rho)/\rho$). The overdispersion $\rho$
(`overdispersion`), the correlation between two people's deaths in the same interval, is
shared by every cohort and has a flat prior on $[0, 1]$; $\rho = 0$ is the binomial Ragonnet et al.
used. It absorbs variation beyond the binomial (heterogeneity within a cohort, how deaths were
counted, and where the landscape cannot follow a cohort's exact curve), so that large cohorts do
not pin their curves down more tightly than the model can honour. This uses each death once,
weights cohorts by their size, and handles reports of no deaths directly.

**The O shares.** The cohort curves barely identify $D_y$ and $v_F$, which set how prevalence
spreads along the focus axis: in a fit to the curves alone, $D_y$ went to the bottom of its prior,
$v_F$ spread over most of its range, and the O share of pulmonary prevalence rose to about 80%. So
the likelihood also has the three studies that report both O and C cohorts (Baart De La Faille,
Furth, Magnusson; `CohortLikelihood.open_share_counts`). Study $s$'s $O_s$ O patients out of its
$N_s$ O and C patients (summed cohort sizes) are

$$O_s \sim \text{BetaBinomial}\big(N_s,\ q,\ \rho_S\big)$$

(`CohortLikelihood.open_share_loglik`), where $q$ is the O share of pulmonary prevalence (the
steady state of section 3 at or above $y_O$, over all pulmonary prevalence;
`CohortModel.open_share`) of a typical cohort: both drifts at their between-cohort means
($z = 0$) and the mean background death rate. The studies differ (47%, 68% and 48% O) far
more than a binomial allows, so they have their own overdispersion $\rho_S$
(`open_share_overdispersion`, flat prior on $[0, 1]$). The shares describe patients diagnosed in
those studies, not true prevalence (section 11), and Baart De La Faille's split may be by smear
status at discharge rather than admission (TASKS C7).

## 7. Background mortality

The cohorts report deaths from all causes, so each cohort $i$ has a background (non-TB) death rate,
fixed as Ragonnet et al. set it (supplement section 3; `review_classes.R` and
`random_effect_model_fitted_mu_substracted_tb_mortality.stan` in romain-ragonnet/tb_natural_history),
in `tb_acf.cohort_stage.background_mortality`:

$$\mu_i = \psi_i - \pi_i.$$

- **All-cause mortality $\psi_i$.** For a cohort with an age distribution, the England and Wales
  life-table death rate (ONS) for its sex (from the cohort's name: women, men, or the mean of the
  two) in calendar year $\lfloor (t^\text{start}_i + t^\text{end}_i)/2 \rfloor$, averaged over
  single years of age, each age band's weight spread evenly over its years. For a cohort without
  one (40 of 60), `UNKNOWN_AGE_RATE`. Ragonnet et al. estimated $\psi_i$ with a gamma prior centred
  there; here it is fixed at that centre.
- **Population TB mortality $\pi_i$.** $\pi(t) = a e^{-b(t - 1900)}$ in calendar year $t$, with $a$
  and $b$ fitted to TB mortality in Sweden (1901-1935) and Denmark (1925-1934), each point Normal
  about $\pi(t)$ with a common SD (least squares: the maximum-likelihood estimate of Ragonnet et
  al.'s model, which they estimated in their MCMC), and averaged over the recruitment period:
  $$\pi_i = \frac{1}{t^\text{end}_i - t^\text{start}_i} \int_{t^\text{start}_i}^{t^\text{end}_i} \pi(t)\,dt.$$

Both rates are constant over each cohort's follow-up. Ragonnet et al.'s approximations are kept,
for consistency with their analysis: an open-ended age band "lo-100" counts as the ten years
lo-(lo + 10); $\psi_i$ is read at one calendar year while $\pi_i$ averages over the recruitment
period; and a cohort of unknown age gets `UNKNOWN_AGE_RATE` whatever its period. The data come
from Ragonnet et al.'s repository (`tools/download_ragonnet_mortality.py`). Curves not tied to a
cohort (a typical or new cohort) use the mean of the cohorts' rates.

## 8. Priors

`tb_acf.cohort_stage.fit.PRIORS` defines the prior of every shared site, with its units and
meaning; `prior_table()` renders them (notebook 03). The cohort effects $z_i$ are standard normal.
All priors are flat on the natural scale, or on the log scale for positive rates of unknown order
of magnitude, except:

- **`extent_diffusion`** is lognormal. On the 6 x 6 grid, values of $D_x$ below about 0.01 per year
  change the curves by less than 0.005, because the grid's own numerical diffusion (about
  $|v| h / 2$, $h = 1/6$) swamps them. The likelihood is flat there, and with a flat prior the
  sampler drifted to whatever floor the prior had. The lognormal prior says that some waxing and
  waning of extent is expected, without picking a value the data can see. What the cohorts
  identify is the total extent diffusion, $D_x$ plus the grid's; a finer grid would make the
  prior matter more.

## 9. Sampling

NUTS (numpyro; `run_nuts_chunked`):

- the $z_i$ sampled directly (the non-centred parameterisation) with the shared sites;
- a dense mass matrix over the shared sites, which are correlated, and a diagonal one for the
  $z_i$; maximum tree depth `NUTS_SETTINGS` (at most 255 gradient steps per draw);
- 4 chains in parallel, started near an earlier fit's posterior (`INIT_VALUES`, each $z_i = 0$);
- draws and the sampler state saved after warm-up and after every chunk of draws, so a run can be
  inspected while it runs and extended (`--extend`) without repeating warm-up.

Most of the run time is early warm-up, before the step size and mass matrix adapt: with trees at
the 255-step cap each iteration takes one to two minutes (warm-up was 3.2 of the development
fit's 4.2 hours). After adaptation a draw takes about 36 gradient steps.

**Convergence targets** (AGENTS.md): R-hat below 1.05 (below 1.2 for quick development runs)
while developing; at most 1.01, with enough effective samples, for reported results.

## 10. What the progression stage takes

For now, the posterior means of $v_C$, $D_x$, $D_y$ and $v_F$ are fixed values in
`tb_acf.parameters`, and the progression stage runs the landscape at them, with $v_O$ at the
posterior mean of $\bar v_O$ (`tb_acf.progression_stage.model`): the landscape of a typical
cohort. How the cohort stage's uncertainty is carried into the progression stage (posterior draws,
a summary prior, or a joint fit) is still open (TASKS D7).

## 11. Known limitations

- **Focus threshold and O shares.** $y_O$ is fixed, and the three studies' O shares anchor the
  focus axis through it, although they describe diagnosed patients rather than true prevalence,
  and only three studies inform $\rho_S$.
- **Extrapulmonary disease** is fixed in the cohort stage, which has no extrapulmonary data: its
  extent drift was set so that it was a plausible share of passive detections in the simulation
  stage's demo settings (`tb_acf.parameters`).
- **Background mortality** is fixed and constant over follow-up (section 7), although each
  cohort ages and population TB mortality falls during it.
- **Grid resolution.** $D_x$ is identified only together with the grid's numerical diffusion, so
  the progression stage (and later the simulation stage) must use the same grid for the estimates
  to carry over.
- **Correlated drifts** are an assumption the data cannot test (section 5); it would matter if a
  later stage let $v_C$ vary between settings.
