# Alternative approaches considered

Approaches to the landscape stage that we proposed or tried, then replaced, collated on 1 January 2027 from the
saved agent conversations (24 November 2026 onwards), the method documents and the git history. Each is written as
**one difference from the current model** (`landscape-stage.md`, `active-tb-landscape.md`), so it could be
rerun as a sensitivity analysis.

- *Not run* means we only discussed it. Everything else was at least fitted or calculated.
- **Recheck** means the reason came from fits that no longer represent the accepted one, so it may not hold now. Until
  30 December the fits had a strong pull from C to O as disease extends (or the reason assumed one). The accepted fit
  has almost none.
- Most fits were quick ones, many with every cohort sharing the same parameters. Log-likelihood differences are
  indicative, and can't be compared between rows.

## 1. Alternatives with an epidemiological message

| Alternative | Why we discarded it |
|---|---|
| New pulmonary disease starts evenly spread across focus, rather than all at the C end | Too much disease ended up O: 79-98% of pulmonary patients, against 56% in the studies. Starting at the C end fitted better (by about 14 log-likelihood units) with no extra parameter. **Recheck** |
| No focus dimension: O and C patients follow one pathway and differ only in extent at diagnosis | C patients died far too often: 38% at 10 years, against 22% in the 6 x 6 model. With O and C merged completely, the fit to deaths was much worse again. |
| One extent diffusion shared by O and C disease | C disease is rarely fatal, so sharing O's diffusion forced it to be very brief (about 1% still C at 2 years). Splitting it did not lengthen C disease by itself; that also took the change to Pe and the conversion and reversion studies. |
| Fit to deaths and O shares only, without the studies of conversion (C to O) and reversion (O to C) | Two different natural histories fitted: brief C disease pulled towards O, or slow C disease moving both ways by chance. Adding both studies settled on the second, though this leans heavily on one reversion study of 62 people. |
| Fit to deaths only, without the studies' O shares | Deaths say little about movement along focus. The O share rose to about 80%, against 47-68% in the studies as then counted. |
| No pull towards O as disease extends (focus drift fixed at zero) (*not run*) | Kept because it was meant to link extensive disease with O disease. It is now estimated at almost zero, which we chose to keep as a finding. **Recheck** |
| Extrapulmonary disease as the low end of the focus axis, rather than its own row | Its course was extrapolated from C disease, so it healed within months: 20% of incidence, but about 2-4% of prevalence and 1% of detections. |
| Extrapulmonary disease becomes pulmonary through the calibrated focus diffusion | Focus diffusion was then near zero, so almost nobody moved. It now has its own one-way rate. |
| Cohorts start as a random sample of prevalent disease, rather than as patients at diagnosis (weighted towards greater extent) | The cohorts were diagnosed patients. It also fitted about 35 log-likelihood units worse. **Recheck** |
| Diagnosis removes people from the undiagnosed pool fast enough to matter (0.5, 1 or 2 per year) | Fitted worse (by 8, 14 and 22), and when estimated the rate went to zero. The version with an estimated rate is still listed as a main analysis, so this is not fully closed. **Recheck** |
| Baart De La Faille's patients split into O and C by later smear status, as Ragonnet et al. did | All were smear-positive at admission, so the split selects on the outcome (43-55% against 2-13% dead at 2 years). Pooling them as O barely changed the estimates. |
| Ignore differences between cohorts (one set of parameters for all) | Real differences would be treated as noise, making the results look too certain. Used only for quick checks. |

## 2. How O and C are defined and observed

| Alternative | Why we discarded it |
|---|---|
| O/C threshold at 0.6, 0.7 or 0.75-0.8, rather than 0.5 | Arbitrary. 0.5 is the midpoint and a row boundary on every even grid. 0.5 to 0.8 fitted almost equally well, because the drifts rescale. |
| Estimate the threshold | It settled on boundaries between grid rows, so the grid was choosing the value. |
| Set the threshold to match the observed O share (*not run*) | It would use up the O-share data on placing the threshold, leaving nothing to inform the drifts. |
| Being O depends on extent as well as focus | Fitted about 17 log-likelihood units worse, and made the O share too low. **Recheck** |
| Diagnosis rises with the square of extent, not in proportion | Proportional is simpler and easier to justify. The square fitted slightly better, but with nearly everyone O, and was only tried with even entry across focus. **Recheck** |
| Some diagnosis even at minimal extent | Dropped for simplicity; no fit was reported. |
| Exclude all Baart De La Faille cohorts, or only their O share | Parameters barely changed without the cohorts. Pooling keeps the data and treats patients as they were at admission. |

## 3. Movement through the landscape

| Alternative | Why we discarded it |
|---|---|
| A free rate for each transition, rather than drift and diffusion | The data can't identify them all: on the 2 x 2 grid, two of the 12 rates ran to their upper limit. This matters if the 2 x 2 model is offered as a recipe. |
| Extent drift that changes with extent (for example, runaway progression once advanced) (*not run*) | More complexity than current data call for. First candidate to add back. |
| Focus drift that acts even at minimal extent | It would carry new disease towards O before it had progressed, eroding the separate C course. |
| Focus drift that slows near the O end | No better fit, and the shape of prevalence barely changed. **Recheck** |
| Separate, freely estimated healing or TB death rates | Healing and death follow from drift and diffusion at the edges of the landscape, which needs no extra parameters. Freeing healing is the first relaxation if later data disagree. |
| Healing from any extent, or from a fixed band of low extent (*not run*) | Recovery should pass back through minimal disease. |
| Recovery at a constant rate from the lowest extent, or as the ordinary leftward movement off the grid | Neither converges as the grid is refined: with the first ever fewer people recover, with the second ever more. |
| Focus as a measure of bacillary load | Extent carries load. Separating it from access to the airways lets disease be extensive without being O. |
| Diagonal moves between cells (*not run*) | Successive moves on the two axes have the same effect, without more parameters. |
| Some people have inherently more aggressive disease (frailty) (*not run*) | The cohort curves could be fitted without it, and the model is already more detailed than published ones. |
| Extent diffusion linear in focus on the natural scale, not the log scale (*not run*) | It can go negative at the C end. |

## 4. Extrapulmonary disease

| Alternative | Why we discarded it |
|---|---|
| A separate compartment outside the landscape, or a single compartment without extent (*not run*) | It can become pulmonary, so it shouldn't be wholly separate, and a full row is consistent with the rest. |
| Its own death rate | Extra structure. Its own drift and diffusion can already set its fatality. |
| Share pulmonary disease's extent diffusion | It gave implausible results: either half of all prevalence, or almost no deaths. |
| Estimate its parameters, or fit to a target share of prevalence (*not run*) | The cohorts include no extrapulmonary patients, and its prevalence is not measured. |

## 5. Parameters, priors and differences between cohorts

| Alternative | Why we discarded it |
|---|---|
| Calibrate extent drift and diffusion, rather than Pe (drift over diffusion) and diffusion | Deaths mainly inform Pe. A flat prior on drift unintentionally favoured high diffusion, and so brief C disease. We had tried Pe at the C end in November and gone back to drift, before the model changed. |
| Separate between-cohort SDs for O and C | C cohorts could all drift to one side of their own average, which then no longer described them. The cost of one SD is assuming O and C cohorts vary equally. |
| Each cohort's effect moves both its O and C drifts | The two SDs could stand in for each other, and the fit did not converge. |
| Two independent effects per cohort | Each cohort informs mainly one drift, so half the effects came from the prior. It also sampled poorly. |
| Only the O drift varies between cohorts | No epidemiological reason to treat two similar parameters so differently. |
| Every landscape parameter varies between cohorts (*not run*) | Each cohort's data can't support that many values. |
| Link cohorts from the same study (*not run*) | Kept simple; period and sex may matter as much as study. |
| Fix the C drift, focus diffusion and focus drift at chosen values | The values were hard to justify, and the fixed C drifts we tried gave poor fits or implausibly fast healing. |
| Estimate drifts at the extreme ends of the focus axis, not the middles of the O and C halves | The ends are extrapolations, and on the 2 x 2 grid the two were almost perfectly correlated. |
| Flat prior on extent diffusion, with a floor | The estimate followed whatever floor we chose, because the grid hides very small values. |
| Focus drift that can only be towards O (prior 0 to 5, rather than -5 to 5) | The estimate sat against the limit at zero. Allowed to be negative it is still about zero (-0.02, -0.08 to 0.05), and the other estimates barely change. |
| Informative or narrower priors on focus drift | We know too little to justify an informative one, and limits of 1 and 2 cut off plausible values. **Recheck** |

## 6. Likelihood, background mortality and grid

| Alternative | Why we discarded it |
|---|---|
| Fit cumulative percentages dead with log-normal error | Successive values count the same deaths again, cohort size barely counts, and reports of no deaths can't be represented. |
| Binomial likelihood without overdispersion, as Ragonnet et al. used (*not run*) | It would treat large cohorts' curves as known almost exactly. |
| One overdispersion for both deaths and O shares, or a fixed value for O shares | They are different kinds of variation, and the fixed value came from the same studies we were fitting. |
| One background death rate for every cohort | 1 in 70 per year explained nearly all the C deaths. Rates now follow each cohort's age, sex and period, as in Ragonnet et al. |
| Estimate background death rates, as Ragonnet et al. did (*not run*) | Kept fixed for simplicity; their priors were tight anyway. |
| Leave out Lindhart's Danish cohorts (*not run*) | A consideration for now. On average, the model has too few early deaths only in these cohorts (31% dead at 1 year, against 44% observed; the other O cohorts 27%, against 26%). They come from a national file of notified cases and of deaths, so may include people notified close to death (not checked). They are about a third of O patients. |
| Exclude small cohorts or those reporting no deaths (*not run*) | Excluding cohorts with no deaths selects on the outcome. |
| Use pooled conversion and reversion rates from the Sossen et al. review | The pool mixes different definitions, so we used individual studies' counts. Its reversion estimate leans towards the natural history we did not adopt. |
| Upwind or evenly split rates between cells, rather than Scharfetter-Gummel | Upwind rates spread people along focus much faster than low focus diffusion implies, and have kinks that made the sampler diverge. Evenly split rates can be negative on coarse grids. |
| Derive the 2 x 2 or 4 x 4 model by averaging the 6 x 6 results | It gave 54% of O patients dead at 10 years, against 71%. Each grid needs its own fit. |

## Still open, so not listed as discarded

- Leaving out the conversion or reversion study, a lower threshold for "positive" in the conversion study, and a wider range for Pe at the C end.
- Relapse after healing, which the model does not include.
- A separate landscape for children.

## Coverage

Conversations before 24 November 2026 are no longer on the computer used. For that period this relies on the first design note,
the task list and the commit history, so options that were only discussed then may be missing.
