# Landscape stage: method

How the natural history of untreated active TB is estimated from the historical cohorts. This is
the method in one place. The code it describes is in `tb_landscape.landscape_stage`; the landscape itself
is designed in [`active-tb-landscape.md`](active-tb-landscape.md); the fit is run by
`tools/run_landscape_stage.py` and shown in [`03-LandscapeStage.ipynb`](../notebooks/03-LandscapeStage.ipynb).
Values (priors, fixed parameters, thresholds) are defined once, in code, and named here rather
than repeated; the notebook renders them.

## 1. Data

The 60 cohorts of people with untreated TB compiled by Ragonnet et al. (CID 2021), extracted from
their code by `tools/extract_ragonnet_cohorts.py` (`tb_landscape.landscape_stage.data.load_cohorts`), as
56 cohorts:

- 41 O and 15 C cohorts (below), using Ragonnet et al.'s classification by sputum smear, except
  Baart De La Faille's (below);
- for each cohort, the cumulative percentage dead at reported times after diagnosis (whole
  years, up to 31), the cohort size, the years of recruitment and, for 20 cohorts, the age
  distribution.

Deaths are from all causes.

**Baart De La Faille.** All of Baart De La Faille's patients were smear-positive at admission to the
sanatorium. Ragonnet et al. split each of the four periods' patients by smear status before
discharge, into 534 who stayed positive (their "smear-positive" cohorts) and 597 who became negative
(their "smear-negative", "smear unsure" cohorts); 2,484 patients who were negative at admission
were not included (Tiemersma et al.). A split by later course selects on the outcome: two-year
deaths were 43-55% in the first group and 2-13% in the second. So each period's two cohorts are
pooled into one O cohort, the patients as they were at admission (`pool_baart`: summed sizes,
size-weighted percentages dead), and Baart De La Faille gives no O share (section 6). Whether
follow-up started at admission or at discharge is not known (TASKS C7); if at discharge, the pooled
cohorts are the patients who survived their sanatorium stay.

**O and C.** The cohorts are of two kinds. Tiemersma et al. (PLoS ONE 2011) map them to
smear-positive and smear-negative disease; most of the original studies called them "open" and
"closed" TB, by whether bacilli were readily found in the sputum. Here they are **O** and **C**:
the two kinds of cohort, and the two ends of the pulmonary focus axis where they start
(section 3).

## 2. The cohort model

A fixed group of people with untreated active TB and no transmission
(`tb_landscape.landscape_stage.model.build_cohort_model`):

- **Active TB** is the focus x extent landscape of `active-tb-landscape.md`: one extrapulmonary
  row and 6 pulmonary focus rows (from the C end, $y = 0$, to the O end, $y = 1$) by 6 extent columns in
  the main analysis (coarser grids: section 11). Drift and diffusion
  move people between adjacent cells with Scharfetter-Gummel rates; they heal out of the first
  extent column to `recovered` and die of TB out of the last. On the pulmonary axis the extent
  drift is $v_x(y) = v_C(1 - y) + v_O\,y$, from $v_C$
  (`extent_drift_closed`, $y = 0$) to $v_O$ (`extent_drift_open`, $y = 1$); the extent
  and focus diffusions are $D_x(y)$ and $D_y$ (`focus_diffusion`), with $D_x(y)$ log-linear in focus through $D_C$
  (`extent_diffusion_closed`) at $y = 0.25$ and $D_O$ (`extent_diffusion_open`) at $y = 0.75$
  (`active-tb-landscape.md`, "How movement varies across the landscape"); and the focus
  drift between pulmonary rows is $v_y = v_F\,x$ (`focus_drift`).
- **Extrapulmonary disease** is its own row, with its own extent drift and diffusion, and people
  move from it into the first pulmonary row at a constant rate (never back). A share
  `extrapulmonary_share` of new active TB starts there; the rest starts in the first pulmonary row,
  at the C end. No cohort was extrapulmonary, so all four are fixed here (`tb_landscape.parameters`;
  [`extrapulmonary-tb.md`](extrapulmonary-tb.md)); the row matters to the cohorts only through the people it
  passes into the first pulmonary row, which add to the C end and so lower the O share. At 100
  draws of a fit without the change, the O-share log likelihood moved by a median of -0.4 (5-95%
  -4.6 to +1.4) and the deaths' by +0.1 (-0.8 to +1.5). So the fit is also run without
  extrapulmonary disease (`--without-extrapulmonary`, `extrapulmonary_share` 0), the cohorts'
  pulmonary landscape alone: closer to the data, while the analysis with it carries on to the
  progression stage.
- **Background death** leaves every compartment (active and recovered) at the cohort's own
  fixed rate (section 7).

The pulmonary grid is a numerical resolution of a continuous landscape, not part of the model. At the
same parameters, 3 x 3 visibly distorts the timing of deaths; fitted on a coarse grid, the parameters
absorb some of that (section 11).

## 3. Where each cohort starts

The cohorts were recruited at diagnosis, so each starts as patients at diagnosis, given the natural
history that cohort has (`tb_landscape.active_course.diagnosed_start`). Diagnosis is a hazard $r\,x$: zero at minimal extent, $r$ (`diagnosis_rate`) at full extent,
standing for the symptoms and smear positivity that grow with extent and lead to diagnosis.
With constant entry $e$ into the first extent column (pulmonary entry into the first row), the
expected time one entrant spends undiagnosed in each active cell is

$$\tau = \big(-(Q_A - \mathrm{diag}(r\,x))\big)^{-1} e,$$

where $Q_A$ is the generator restricted to the active cells (moves, healing, TB death and
background death), and diagnoses come out of each cell at $r\,x\,\tau$. At $r = 0$ (no depletion),
$\tau$ is the steady-state prevalence of untreated TB, and patients at diagnosis are prevalence
times extent. This is the limit of rare diagnosis, not the absence of diagnosis. With $r > 0$, people are diagnosed
before their disease extends as far, and more so where it progresses faster, so patients at diagnosis have less
extensive disease and fewer are O. Every cohort was pulmonary, so the distribution at diagnosis is then restricted to the
cohort's band of the pulmonary axis (never the extrapulmonary row) and normalised to one person:

- O cohorts: $y \ge y_O$ (`OPEN_FOCUS_MIN`);
- C cohorts: $y < y_O$.

The start is recomputed for every cohort at every parameter value, because it depends on that
cohort's drifts. O and C cohorts share everything else. Diagnosis is not a flow of the cohort
model: after diagnosis the cohorts were followed untreated.

**The threshold $y_O$.** Focus has no natural markers, so $y_O$ is a convention that gives the focus axis its
units (`active-tb-landscape.md`, "Two dimensions of disease"): the middle, 0.5, which is a row boundary on any even grid. At another threshold
the drifts rescale, and the cohorts' curves and the O share barely change. In pooled fits (every
cohort at the same drifts), $y_O$ = 0.5, 0.6, 0.7 and 0.8 gave log-likelihoods within 2.6 of one
another and fitted O shares of 0.52-0.55, with $v_F$ from 0.85 to 1.30 per year rising with $y_O$
(made with Baart De La Faille's cohorts as Ragonnet et al. used them). The studies' O shares then
tie the O share at diagnosis above it to the data (section 6), which is what anchors the focus axis.

**Two main analyses.** $r$ is fixed at 0, and estimated (`DIAGNOSIS_RATE_PRIOR`, flat on $[0, 2]$ per
year, shared by every cohort; `tools/run_landscape_stage.py --estimate-diagnosis-rate`). In pooled
fits the estimate went to its lower bound, and $r$ fixed at 0.5, 1 and 2 lowered the
log-likelihood by 8, 14 and 22, at 1 and 2 by giving up on the O shares. $r = 0$ is carried forward
to the progression stage for parsimony.

## 4. Each cohort's curve

The cohort model is linear with constant rates, $dy/dt = Q y$, so it is solved exactly
(`CohortLikelihood.curve`): $Q$ is the Jacobian of the model's vector field, and

$$y(t + \Delta t) = e^{Q \Delta t}\, y(t), \qquad \Delta t = \texttt{COHORT\_DT},$$

one matrix exponential and then repeated products. The cumulative proportion dead is
$F(t) = 1 - \sum y(t)$ (one person at the start). This matches the ODE solver to its tolerance,
and its gradient compiles in seconds. The data are at whole years, so the fit steps a year at a time
(`FIT_DT`), which gives the same likelihood; `COHORT_DT` is for drawing curves.

## 5. The estimated drifts, and how cohorts vary

**The drifts estimated are at the middles of the two halves.** The landscape's extent drift is a
straight line along the pulmonary focus axis, and two points fix a line. The landscape stage estimates its
values at the middle of the O half, $v_O^\text{mid} = v_x(0.75)$, and of the C half,
$v_C^\text{mid} = v_x(0.25)$ (the middles of `FOCUS_BANDS`). The landscape itself is written in the
drifts at the ends of the axis (`end_drifts`):

$$v_O = \tfrac{3}{2} v_O^\text{mid} - \tfrac{1}{2} v_C^\text{mid}, \qquad
v_C = \tfrac{3}{2} v_C^\text{mid} - \tfrac{1}{2} v_O^\text{mid}.$$

The drifts at the middles describe typical O and C disease, and are defined the same way on every grid (their
estimates still differ between grids, section 11); on a 2 x 2 grid they are the drifts of its two rows. The drifts at the ends, estimated until December 2026,
are extrapolations beyond the outermost rows, most of all on coarse grids: in a trial 2 x 2 fit their
means were correlated at -0.999 and the chains had not converged after 200 draws (R-hat 1.055).

**Drift as Pe times diffusion.** Each of the two is sampled as a Peclet number, drift over diffusion ($\text{Pe}_x$ of
`active-tb-landscape.md`, at $y = 0.75$ and $0.25$):
$v_O^\text{mid} = \text{Pe}_O D_O$ and $v_C^\text{mid} = \text{Pe}_C D_C$. Pe sets whether a course ends in healing or death and
the diffusion how fast (`active-tb-landscape.md`, "What the structure implies"). This changes only what the priors are flat on (section 8).

**Between cohorts.** Each cohort $i$ has one standardised effect $z_i \sim \text{Normal}(0, 1)$ that
moves the Pe, and so the drift, at the middle of its own half; the other stays at the mean
(`tb_landscape.landscape_stage.fit.hierarchical_model`):

$$\text{O cohort: } v^\text{mid}_{O,i} = \bar v^\text{mid}_O + \sigma_O\, z_i,\; v^\text{mid}_{C,i} = \bar v^\text{mid}_C; \qquad
\text{C cohort: } v^\text{mid}_{C,i} = \bar v^\text{mid}_C + \sigma_C\, z_i,\; v^\text{mid}_{O,i} = \bar v^\text{mid}_O,$$

with $\bar v^\text{mid}_O = \overline{\text{Pe}}_O D_O$ and $\sigma_O = \sigma_\text{Pe} D_O$, and the same for C, with the same $\sigma_\text{Pe}$.

- A cohort's own kind of disease varies in how it ends: $\sigma_\text{Pe}$, one SD for the 41 O and 15 C cohorts. This assumes that
  both kinds vary equally in Pe. With an SD each, the C cohorts' could grow until all 15 lay on one side of
  $\overline{\text{Pe}}_C$, which then described only the C rows of the O cohorts (section 8).
- An earlier version moved both drifts by the same $z_i$. Faster progression at either end raises
  a cohort's mortality, so the two SDs could stand in for each other: a ridge in the posterior
  that ended in a funnel at $\sigma_O \to 0$. In a 4-chain run with 400 draws per chain, one chain
  went along it (for about 100 draws $\sigma_O$ about 0.003 and $\sigma_C$ about 0.5, against
  0.045 and 0.1 in the others), with all 12 of the run's divergences, and the SDs did not converge
  (R-hat 1.11).
- $D_C$, $D_O$, $D_y$, $v_F$, the overdispersion $\rho$ (section 6) and, when estimated, $r$ are shared by all cohorts. Cohorts are otherwise
  independent, including cohorts from the same study.

Sites (names in code): the means and SDs of Pe, `extent_peclet_open_mean`,
`extent_peclet_closed_mean` and `extent_peclet_sd`, and $z_i$ `z`. Deterministic sites give the drifts: $\bar v^\text{mid}_O$ `extent_drift_open_mid_mean`, $\sigma_O$
`extent_drift_open_mid_sd`, $\bar v^\text{mid}_C$ `extent_drift_closed_mid_mean`, $\sigma_C$
`extent_drift_closed_mid_sd`; and at the ends, of each cohort,
`extent_drift_open` and `extent_drift_closed`; and of the typical cohort ($z = 0$), $\bar v_O$ and
$\bar v_C$, `extent_drift_open_mean` and `extent_drift_closed_mean`.

## 6. Likelihood

As in Ragonnet et al., the data are the deaths $d_{ik}$ between cohort $i$'s report at $t_k$ and its
previous one (at $t_{k-1}$, or diagnosis), among the $n_{ik}$ alive at the previous one. Both are
reconstructed from the reported cumulative percentages $P$ and the cohort size $N_i$ as Ragonnet et al.
did: $d_{ik} = \text{round}((P_k - P_{k-1}) N_i / 100)$ and $n_{ik} = \text{round}((1 - P_{k-1}/100) N_i)$
(`tb_landscape.landscape_stage.data`). Having survived to $t_{k-1}$, the probability of dying by $t_k$ is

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

**The O shares.** The cohort curves barely identify $D_y$ and $v_F$, which set how disease
spreads along the focus axis: in a fit to the curves alone (before entry moved to the C end), $D_y$
went to the bottom of its prior, $v_F$ spread over most of its range, and the O share of pulmonary
prevalence rose to about 80%. So the likelihood also has the studies that report both O and C
cohorts (Furth and Magnusson; Baart De La Faille's are all O, section 1;
`CohortLikelihood.open_share_counts`). Study $s$'s $O_s$ O patients out of its
$N_s$ O and C patients (summed cohort sizes) are

$$O_s \sim \text{BetaBinomial}\big(N_s,\ q,\ \rho_S\big)$$

(`CohortLikelihood.open_share_loglik`), where $q$ is the O share of pulmonary patients at diagnosis
(the distribution of section 3 at or above $y_O$, over all pulmonary patients;
`CohortModel.open_share`) of a typical cohort: both drifts at their between-cohort means
($z = 0$) and the mean background death rate. The studies differ (68% and 48% O) far
more than a binomial allows, so they have their own overdispersion $\rho_S$
(`open_share_overdispersion`, flat prior on $[0, 1]$).

**Conversion from C to O.** The deaths barely identify how long C disease lasts, so the likelihood also has a
study of untreated people with active disease on X-ray and negative bacteriology, by when they first turned
positive (`tb_landscape.landscape_stage.conversion.FRIMODT_MOLLER`, which holds the counts and their source;
`--without-conversion` leaves it out). With $G(t)$ the model's proportion ever positive by year $t$
(`CohortLikelihood.conversion_curve`), the numbers first positive in each year, and never positive, are
multinomial with probabilities $G(1)$, $G(2) - G(1)$, $G(3) - G(2)$ and $1 - G(3)$.

- **Start.** They were found by an X-ray survey, not by diagnosis, so they start as steady-state prevalence
  restricted to $y < y_O$, not weighted by extent.
- **Event.** Conversion is the first time someone reaches $y \ge y_O$. They were retested every 3 months, so few
  first conversions would be missed. People who heal or die first stay in the denominator, as in the study's.
- **Between cohorts.** The study is one more C cohort, with its own effect (`z_conversion`) from the same
  distribution as the others, so it informs the typical cohort only as far as C cohorts resemble one another.
- **Main weakness.** The study's positive is smear *or* culture, and its people were negative by both. Here O means
  smear-positive, and C cohorts include smear-negative, culture-positive patients. So this overstates how fast C becomes O.
  Moving `positive_focus_min` below $y_O$ tests that.

**Reversion from O.** Conversion does not show whether people move back, so the likelihood also has a study of untreated
smear-positive people with suggestive X-rays, by their state 18 months later (`tb_landscape.landscape_stage.conversion.RAJ_NARAIN`,
which holds the counts and their source; `--without-reversion` leaves it out). The numbers dead, still positive and negative are
multinomial, with the model's proportions dead, active at $y \ge y_O$, and healed or active below $y_O$ at that time
(`CohortLikelihood.reversion_outcome`).

- **Start.** They were found by a survey, so they start as steady-state prevalence restricted to $y \ge y_O$, not weighted by extent.
- **Event.** Only their state at the second examination counts: someone who turned negative and then positive again is positive.
- **Between cohorts.** The study is one more O cohort, with its own effect (`z_reversion`).
- **Weaknesses.** Negative there is by culture, stricter than leaving O, so this understates reversion. Its people have the
  mean background death rate of the other cohorts, not one for rural India in the 1960s. The numbers are from the institute's
  published summary, not the original paper.
- **Not used:** the pooled reversion rate of Sossen et al. 2023, or its other two prospective cohorts (Marshall 1948 selected acute
  bilateral disease; Beeuwkes 1942 gives only a window of 6 to 60 months).

## 7. Background mortality

The cohorts report deaths from all causes, so each cohort $i$ has a background (non-TB) death rate,
fixed as Ragonnet et al. set it (supplement section 3; `review_classes.R` and
`random_effect_model_fitted_mu_substracted_tb_mortality.stan` in romain-ragonnet/tb_natural_history),
in `tb_landscape.landscape_stage.background_mortality`:

$$\mu_i = \psi_i - \pi_i.$$

- **All-cause mortality $\psi_i$.** For a cohort with an age distribution, the England and Wales
  life-table death rate (ONS) for its sex (from the cohort's name: women, men, or the mean of the
  two) in calendar year $\lfloor (t^\text{start}_i + t^\text{end}_i)/2 \rfloor$, averaged over
  single years of age, each age band's weight spread evenly over its years. For a cohort without
  one (36 of 56), `UNKNOWN_AGE_RATE`. Ragonnet et al. estimated $\psi_i$ with a gamma prior centred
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

`tb_landscape.landscape_stage.fit.PRIORS` defines the prior of every shared site, with its units and
meaning; `prior_table()` renders them (notebook 03). The cohort effects $z_i$ are standard normal.
All priors are flat on the natural scale, or on the log scale for positive rates of unknown order
of magnitude, except:

- **`extent_diffusion_closed` and `extent_diffusion_open`** are lognormal, with the same prior, independently. On the 6 x 6 grid, values of $D_x$ below about 0.01 per year
  change the curves by less than 0.005, because the grid's own numerical diffusion (about
  $|v| h / 2$, $h = 1/6$) swamps them. The likelihood is flat there, and with a flat prior the
  sampler drifted to whatever floor the prior had. The lognormal prior says that some waxing and
  waning of extent is expected, without picking a value the data can see. What the cohorts
  identify is the total extent diffusion, $D_x$ plus the grid's; a finer grid would make the
  prior matter more.
- **Pe, not the drift, has the flat prior** (since 30 December 2026). Pe is what the deaths mainly inform. A flat prior on the
  drift, or on its SD between cohorts, favours large diffusions, because the range of drifts at a given Pe grows with the
  diffusion: it moved the lognormal prior's median for $D_C$ from 0.05 to about 0.095, and shortened C disease.
- **One between-cohort SD of Pe.** With an SD each for O and C cohorts (`20261230T012026Z-9fd3870-4x4_pe_conversion`), some chains
  found a loophole. An O cohort's C rows use the mean $\overline{\text{Pe}}_C$, while C cohorts can move away from it. With the
  C cohorts' SD at about 16, all 15 lay on the same side of the mean (mean $z$ -0.9, where 0 with SD 0.26 is expected), and the
  typical C cohort had 43% TB deaths at 10 years. With one SD their mean $z$ is -0.1.
- **Two solutions, until reversion was added (TASKS C10).** The 4 x 4 fits without extrapulmonary disease, with the conversion study
  (`20261230T021802Z-9fd3870-4x4_pe_one_sd_conversion`) and without it (`20261230T023858Z-9fd3870-4x4_pe_one_sd`), have not converged
  (R-hat 1.7). Each chain is in one of two solutions, and none in B left it. All their chains started at A, as every earlier fit's did.
  Medians, with 95% intervals, for the typical cohort:

  | | A, without the study | A, with it | B, with it |
  |---|---|---|---|
  | Chains | 3 of 4 | 1 of 4 | 3 of 4 (1 of 4 without the study) |
  | $D_C$ | 0.075 (0.020 to 0.162) | 0.049 (0.027 to 0.089) | 0.005 (0.002 to 0.013) |
  | $D_y$ | 0.0013 | 0.0011 | 0.030 |
  | $v_F$ | 1.30 | 0.61 | 0.02 |
  | Still C after 1 year (%) | 10 (1 to 29) | 36 (23 to 49) | 60 (49 to 68) |
  | Ever O by 1 / 2 / 3 years (%; study: 13 / 21 / 29) | 18 / 22 / 23 | 13 / 20 / 22 | 15 / 24 / 30 |
  | TB deaths by 10 years, C / O (%) | 14 / 66 | 17 / 66 | 20 / 63 |
  | O share at diagnosis (%; studies: 68, 48) | 69 | 54 | 43 |
  | Log likelihood of deaths | -923 | -922 | -909 |

  - **What differs** is how people move between C and O. In A, disease is pulled towards O as it extends ($v_F$), with little
    chance movement. In B there is almost no pull: people move both ways by chance, and C disease is slow and steady.
  - **The deaths prefer B**, through the O cohorts' early deaths, which both underestimate (size-weighted, 35% dead at 1 year against
    26% in A and 28% in B).
  - **Conversion** fits both. In B it is predicted without the study (15 / 25 / 31%). In A the study lengthens C disease.
  - **Reversion, not used in these fits, favours B in the one study with smear-positive people and deaths counted** (Raj Narain 1966,
    section 6), by about 7 log-likelihood units. Observed at 18 months: 34% dead, 35% positive, 31% negative. A predicts
    21 / 65 / 14 and B 21 / 52 / 26 (medians, typical cohort). Both predict too few deaths. At 5 years, in 126 people positive by
    smear or culture in the same survey (National Tuberculosis Institute 1974), 49 / 18 / 33 were observed; A predicts 50 / 24 / 26, B 47 / 17 / 35.
  - **The pooled reversion estimate leans towards A.** Sossen et al. put reversion from positive to negative at 33% (19 to 45%)
    over 3 years, mostly in people with minimal disease. Starting from prevalent O disease in the lower half of extent,
    29% (24 to 34%) have ever left O by then in A and 52% (45 to 60%) in B; 28% and 39% are alive and not O at 3 years.
  - **With both studies the chains agree on B** (`20261230T103316Z-9fd3870-4x4_reversion`, 4 x 4 without extrapulmonary disease, a
    development run: R-hat 1.04, 4 divergences, smallest effective sample size 91). Two chains started in each solution (section 9),
    and both that started in A left it in warm-up. Medians: $D_C$ 0.004 (0.002 to 0.010), $D_O$ 0.068 (0.053 to 0.084),
    $D_y$ 0.031 (0.023 to 0.042), $v_F$ 0.01 (0.00 to 0.08). The typical cohort: 60% still C after 1 year, 20% (C) and 62% (O) TB deaths
    by 10 years, O share at diagnosis 43%. Reversion fitted (dead / positive / negative, %): 29 / 47 / 23, with its effect at about $z = 1$, against 34 / 35 / 31
    observed. Not yet known: whether this holds on the 6 x 6 grid, without either study, or under other definitions of positive.
  - In B, $D_C$ is below what this grid resolves, and $\text{Pe}_C$ approaches its lower bound of -40.
- **`focus_drift`** is flat on $[-5, 5]$ per year (since 1 January 2027), so that the data can put the drift in either direction;
  before, on $[0, 5]$, which the accepted fit's estimate of about zero sat against. An earlier bound at 2 cut into the hierarchical posterior (in a
  50/50 timing run, median 1.40, 97.5% point 1.97, 15% of draws above 1.8), although the pooled fits
  were at 0.85-1.30.

## 9. Sampling

NUTS (numpyro; `run_nuts_chunked`):

- the $z_i$ sampled directly (the non-centred parameterisation) with the shared sites;
- a dense mass matrix over the shared sites, which are correlated, and a diagonal one for the
  $z_i$; maximum tree depth `NUTS_SETTINGS` (at most 255 gradient steps per draw);
- 4 chains in parallel, started alternately at two places (`CHAIN_STARTS`, each $z_i = 0$), one in each solution of section 8, so
  that they agree only if the data decide between them. The first is the best pooled fit (`INIT_VALUES`), found by
  L-BFGS-B from several starts; some starts went to a poor local optimum with almost no O share. The second is
  `CHANCE_INIT_VALUES`. Fits before 30 December 2026, 10:00 UTC, started every chain at the first;
- draws and the sampler state saved after warm-up and after every chunk of draws, so a run can be
  inspected while it runs and extended (`--extend`) without repeating warm-up.

Most of the run time is early warm-up, before the step size and mass matrix adapt: with trees at
the 255-step cap each iteration takes one to two minutes. In a timing run of the present model
(50 warm-up and 50 draws, 4 chains, on an Apple-silicon laptop) warm-up took about 2 hours of the
2.2, and after adaptation a draw took about 35 gradient steps and 14 seconds.

**Convergence targets** (AGENTS.md): R-hat below 1.05 (below 1.2 for quick development runs)
while developing; at most 1.01, with enough effective samples, for reported results.

## 10. What the progression stage takes

The progression stage is its own repository, [tb_progression](https://github.com/monash-emu/tb_progression). It installs this package from
a git tag, and with it the published fit (`tb_landscape.landscape_stage.published`; `remote-running.md`).

For now, the posterior means of $v_C$, $D_x$ (for both $D_C$ and $D_O$), $D_y$ and $v_F$ are fixed values in
`tb_landscape.parameters`, and the progression stage runs the landscape at them, with $v_O$ at the
posterior mean of $\bar v_O$: the landscape of a typical
cohort. How the landscape stage's uncertainty is carried into the progression stage (posterior draws,
a summary prior, or a joint fit) is still open (`tb_progression`'s TASKS D7).

## 11. Coarser grids: 2 x 2 and 4 x 4

So that others can use the natural history in simpler models, the same model is also fitted on 2 x 2
and 4 x 4 pulmonary grids (`tools/run_landscape_stage.py --grid-size`). Nothing else changes: the same
parameters, priors, data and formulas for the rates, on fewer cells.

**The 2 x 2 grid** has four pulmonary compartments: a C and an O row, each with low and high extent
(cell centres at 0.25 and 0.75 on both axes). Pulmonary disease starts at C, low extent; heals from low extent; and
dies of TB from high extent. With $n = m = 2$ the rates of `active-tb-landscape.md` ("Rates from each cell") are, in a
row with extent drift $v$ ($v_C^\text{mid}$ or $v_O^\text{mid}$) and extent diffusion $D_x$ ($D_C$ or $D_O$):

| Move | Rate per year |
|---|---|
| Low to high extent | $4 D_x\,B(-v / 2D_x)$ |
| High to low extent | $4 D_x\,B(v / 2D_x)$ |
| Healing, from low extent | $2 D_x\,B(v / D_x)$ |
| TB death, from high extent | the same as low to high extent |
| C to O, at extent $x$ | $4 D_y\,B(-v_F x / 2D_y)$ |
| O to C, at extent $x$ | $4 D_y\,B(v_F x / 2D_y)$ |

TB death equals progression within a row because death is one more step to the right.

**Each grid needs its own fit.** Averaging the 6 x 6 posterior's flows over blocks of cells (the flow
between blocks at steady state over the number in the block) does not reproduce its curves: it gave 54%
of O patients dead at 10 years against 71%. Results for a coarse grid are its compartments' rates, from
joint posterior draws (the rates are correlated), not its drifts and diffusions.

**Structures left out.** One focus row (extent only, C cohorts starting at low extent and O cohorts at
high) would need its own explanation and fitted no better: with the landscape's rates the typical C cohort had
38% dead at 10 years, against 22% on 6 x 6. The 12 rates of the 2 x 2 grid cannot each be estimated freely: in a
pooled fit two ran to their upper bound.

**Runs.**

| Pulmonary grid | Without extrapulmonary disease | With extrapulmonary disease |
|---|---|---|
| 2 x 2 | `20261229T021202Z-6292ea4-2x2_without_ep` | `20261229T021202Z-6292ea4-2x2_with_ep` |
| 4 x 4 | `20261229T022836Z-6292ea4-4x4_without_ep` | planned |
| 6 x 6 | to repeat with the drifts of section 5 (now: `20261228T181330Z-25e34e0-without_ep`) | to repeat (now: `20261228T151405Z-25e34e0-with_ep`) |

**Results without extrapulmonary disease** (29 December 2026, before $D_C$ and $D_O$ were separate, so with one $D_x$; development runs, R-hat at most 1.016;
the 6 x 6 run is the earlier one, with its drifts re-expressed at the middles of the halves). The typical
cohort, posterior medians, with 95% intervals in brackets; the O shares are means:

| | 2 x 2 | 4 x 4 | 6 x 6 |
|---|---|---|---|
| O dead at 1 / 10 / 20 years (%) | 22 / 72 / 77 | 24 / 71 / 77 | 24 / 71 / 77 |
| C dead at 1 / 10 / 20 years (%) | 2 / 20 / 27 | 2 / 22 / 29 | 2 / 21 / 28 |
| Log likelihood of deaths (posterior mean) | -935 | -920 | -915 |
| O share at diagnosis (%; studies: 68, 48) | 84 (56 to 94) | 71 (49 to 89) | 66 (44 to 85) |
| Drift, middle of the O half (per year) | 0.04 (0.01 to 0.06) | -0.10 (-0.16 to -0.06) | -0.12 (-0.18 to -0.07) |
| Drift, middle of the C half (per year) | -1.9 (-4.6 to -0.5) | -0.52 (-0.82 to -0.35) | -0.48 (-0.75 to -0.33) |
| $D_x$ (per year) | 0.100 (0.089 to 0.111) | 0.079 (0.071 to 0.088) | 0.073 (0.066 to 0.082) |

- **Mortality is much the same on every grid**; the 2 x 2 grid has slightly too few early O deaths.
- **4 x 4 is close to 6 x 6 in every row.**
- **2 x 2 has two weaknesses.** Its O share at diagnosis is above both studies'. And its C row is barely
  identified: C disease either heals or moves to O, but the data do not say how fast (healing 3.4 per
  year, 95% interval 0.9 to 9.0), so those rates depend on the priors. Its O row is well estimated: per
  year, 0.43 (0.39 to 0.47) for progression and TB death, 0.36 (0.31 to 0.42) for regression and 0.17
  (0.13 to 0.20) for healing.
- **Extrapulmonary disease makes almost no difference** to the 2 x 2 fit. Its fixed parameters were set on the
  6 x 6 grid; on 2 x 2 an extrapulmonary entrant has a 14% chance of becoming pulmonary, not 10%, and an
  18% chance of TB death on both.

## 12. Known limitations

- **Focus threshold and O shares.** $y_O$ is a convention (section 3); two studies' O shares anchor
  the focus axis through it, and only two inform $\rho_S$.
- **Diagnosis.** The hazard is linear in extent and the same in every row; smear status and
  symptoms, which would make it depend on focus as well, are not modelled.
- **Baart De La Faille.** Whether follow-up started at admission or discharge is not known (section 1).
- **Extrapulmonary disease** is fixed in the landscape stage, which has no extrapulmonary data, and
  there are no cohort data on untreated extrapulmonary TB anywhere. Its parameters are
  placeholders ([`extrapulmonary-tb.md`](extrapulmonary-tb.md)).
- **Background mortality** is fixed and constant over follow-up (section 7), although each
  cohort ages and population TB mortality falls during it.
- **Grid resolution.** $D_x$ is identified only together with the grid's numerical diffusion, so
  the progression stage (and later the simulation stage) must use the same grid for the estimates
  to carry over, and each grid size needs its own fit (section 11).
- **Correlated drifts** are an assumption the data cannot test (section 5); it would matter if a
  later stage let $v_C$ vary between settings.
