# Case detection on the active-TB landscape

**Status:** passive detection and treatment implemented in the simulation stage's
`health_system.py` (section 4), which is on `main` (`docs/natural-history-stage.md`); on this branch
only the extent form (section 8) is used, in `tb_acf.detection`, for detection in contact cohorts. ACF
agreed in outline (section 5), not yet implemented. It covers tasks A6 (passive case detection) and B4 (how screening tools see the
grid) in `TASKS.md`.

This note describes how people leave the active-TB landscape (`docs/active-tb-landscape.md`) by
being diagnosed, either through passive case detection (people presenting for care) or through
active case-finding (ACF, screening). Both processes share one structure: a time-varying rate times
separate effects of extent and focus. This note records that structure, the form chosen for each
axis and process, the reasons for them, and what is still open.

---

## 1. Scope

In scope:

- the rate at which a person in each part of the landscape is detected, for passive detection and
  for ACF;
- how that rate changes over time.

Also described: where detected people go (treatment, section 4.1), as first implemented.

Out of scope here (section 9):

- how grid cells map to observable categories (smear, culture or Xpert, CXR, symptoms);
- costs, false positives and the people screened who do not have TB.

## 2. One form for every detection process

Each detection process $p$ (passive, or one ACF programme) removes people from the active stage at
a hazard that depends on their position $(x, y)$ (extent and focus, as in the landscape note) and
on time:

$$\lambda_p(x, y, t) = r_p(t)\; s_p\; g_p(x)\; h_p(y).$$

| Symbol | Meaning | Units |
|---|---|---|
| $r_p(t)$ | How intensively the process operates at time $t$ | per year |
| $s_p \in [0, 1]$ | Maximum sensitivity: the probability of detection, per contact with the process, at far-advanced airway disease $(x, y) = (1, 1)$. Only where $r_p$ is fixed by a programme (ACF); for passive detection it is absorbed into $r_p$ | probability |
| $g_p(x)$ | Effect of extent, with $g_p(1) = 1$ | none |
| $h_p(y)$ | Effect of focus, with $h_p(1) = 1$ | none |

The processes act at the same time, so their hazards add. In the continuous model they are a
removal term in the advection-diffusion equation (landscape note, section 4.1):

$$\frac{\partial p}{\partial t} = \ldots - \Big(\sum_p \lambda_p(x, y, t)\Big)\, p.$$

Because each hazard is a function of the continuous coordinates, its parameters mean the same thing
at any grid size, as for the drifts and diffusions (landscape note, principle 4 and section 11).

### 2.1 Why the effects of extent and focus multiply

Writing $f_p(x, y) = g_p(x)\,h_p(y)$ assumes that extent and focus act independently. We adopt this
as a general simplifying assumption for the long term, for three reasons:

- **Few parameters.** Each process has about one shape parameter per axis, whatever the grid.
- **Each factor has a clinical meaning.** $g_p$ is "how much disease there is to find" (symptoms,
  radiological visibility). $h_p$ is "how reachable the disease is by the test" (sputum yield,
  airway access). Most clinical knowledge about detection falls on one axis or the other.
- **It matches infectiousness**, which is also a product, $\beta_\text{max}\,x\,y$ (landscape note,
  section 13).

What it cannot express is an effect of focus that changes with extent (for example, CXR picking up
extrapulmonary disease only when it is far advanced). There is no case yet where this matters
enough to justify the extra parameters.

## 3. The form along each axis

Extent and focus have no natural scale: the dynamics define them (constant diffusion and drift on
extent; on focus, entry at the C end, focus drift and the O/C threshold, landscape note section 8), so there is no reason in advance for
detection to be linear in either. Each axis gets the simplest form its clinical meaning allows,
with a parameter only where the shape matters for the results and data could inform it. The two
axes have different reasons, so they have different forms; there is no shared family.

**Extent: $g(x) = x^k$.**

- *No floor* ($g(0) = 0$), conceptually fixed and not a parameter. At minimal pathology there is
  nothing to find, by any method; the incidental finds (a CXR taken for another reason, contacts)
  are few, are closer to ACF, and could not be told apart from the curvature.
- *Curvature $k$*, a parameter for each process. It sets how much undetected disease builds up at
  low extent: the subclinical share of prevalent TB, and the pool ACF works on. It is the main
  difference between passive detection and ACF (section 6).

**Focus: $h(y) = a + (1 - a)\,y$.**

- *Floor $a$*, a parameter for each process: detection of extrapulmonary disease ($y = 0$)
  relative to airway disease ($y = 1$) at the same extent. Severe extrapulmonary disease is found
  by clinical diagnosis but rarely by sputum-based screening, so this is where processes differ.
- *Linear*, conceptually fixed: no data we expect to have could inform a curvature along focus.

## 4. Passive case detection

$$\lambda_\text{passive}(x, y, t) = r_\text{passive}(t)\; x^{k_\text{passive}}\; \big(a_\text{passive} + (1 - a_\text{passive})\,y\big),$$

with $k_\text{passive}$ (written $k$ below) = `detect_extent_power`, $a_\text{passive}$ ($a$) =
`detect_focus_floor` and $r_\text{passive}(t)$ scaled up to
`detect_rate_current` (`tb_acf.parameters` has the values, all placeholders for now).

- **Focus has no effect for now ($a = 1$).** It is coded as a parameter because a fit to
  notifications by type (bacteriologically confirmed, clinically diagnosed pulmonary,
  extrapulmonary) will probably need it. Presenting for care is driven by how much
  disease a person has (symptoms, severity), not by where it is. Severe extrapulmonary disease
  ($x = 1$, $y = 0$) is diagnosed clinically. In practice laboratory tests that work better on
  sputum are part of passive diagnosis, so the true $h_\text{passive}$ probably rises somewhat with
  focus. Keeping it flat for now keeps passive detection clearly separate from ACF, which depends
  strongly on test results and so on focus.
- **Detection rises slowly with extent at first ($k$, expected above 1 in almost every
  setting; a prior, not a constraint).**
  Care-seeking is closer to a symptom threshold than to a straight line: with $k = 1$, a person at
  $x = 0.1$ would be detected at 10% of the far-advanced rate, which is probably too high for
  subclinical disease. This is the continuous version of tb_macroeconomics' rule that only clinical
  disease is detected passively.
- **No sensitivity parameter.** It and the rate could only be estimated as a product, so
  $r_\text{passive}(t)$ is the *effective* rate at which the most severe disease (far-advanced,
  and at the O end once $a < 1$) is detected by the health system: presentation and
  diagnosis together, not the rate of presenting for care. It is *not* the average rate over
  everyone with TB. The case detection rate (CDR) becomes a model output that
  depends on where people are on the grid. Priors carried over from tb_macroeconomics need
  reinterpreting with this in mind.
- **Time profile.** $r_\text{passive}(t)$ follows tb_macroeconomics' historical scale-up
  (`tb_macro.health_system.add_detection`, Vietnam's anchor years): zero until 1957, then a
  half-cosine curve through 1986 (`rel_detect_1986` times the 2007 rate) and 2007
  (`rel_detect_2007` times the current rate) to `detect_rate_current` in 2014, constant after.
  tb_macroeconomics' COVID-19 fall is left out. Model time is placed in calendar time by the
  setting's `start_year` (or its demography); the demo settings all end in 2025. All settings
  share these anchor years and values for now; distinguishing settings comes later.

### 4.1 Treatment

As in tb_macroeconomics (`add_treatment_flows`): detected people move to `treatment`, which ends
after `rx_duration` (6 months) in one of three outcomes, each proportion divided by the duration
to give competing rates:

- *success* (`treatment_success_rate`) to `recovered`;
- *death* on treatment: `prop_unsuccessful_death` of the unsuccessful share, less the background
  deaths expected during the course ($1 - e^{-\delta\mu}$, which leave through background death);
- *relapse*, the rest of the unsuccessful share, back to the minimal-extent column of the active
  grid, entering like new disease (written when that was spread evenly over the focus rows; now the
  first pulmonary row, to be revisited in the simulation stage) (tb_macroeconomics sent it to
  subclinical, low-infectious TB).

Treatment success and the deaths' share are constant placeholders (Vietnam, WHO outcomes
2018-2021), where tb_macroeconomics used yearly data. Deaths on treatment count as TB deaths in
the `tb_deaths` and `tb_mortality_per_100k` outputs, and births replace them.

## 5. Active case-finding

$$\lambda_\text{ACF}(x, y, t) = r_\text{ACF}(t)\; s_\text{ACF}\; x^{k_\text{ACF}}\; \big(a_\text{ACF} + (1 - a_\text{ACF})\,y\big).$$

- **$r_\text{ACF}(t)$ is a programme input**: 1 / (time to screen the population once) while the
  programme runs, zero otherwise. Because it is fixed by the programme, $s_\text{ACF}$ can be
  estimated and keeps its meaning as the sensitivity at far-advanced airway disease, for which
  there is published evidence to base a prior on.
- **Focus matters strongly ($a_\text{ACF} = 0$ for now).** Screening algorithms end in a sputum
  test, so disease without airway access is rarely confirmed. Symptom screening finds some
  extrapulmonary disease, so a fit may later need $a_\text{ACF} > 0$; for some algorithms it
  should be estimated rather than fixed.
- **Detection rises quickly with extent ($k_\text{ACF}$, prior centred below 1).** Screening (CXR
  especially) finds people before they would present: a large share of the cases found in
  prevalence surveys are subclinical.
- **A constant hazard reaches about 63% of people**, not all of them, in the time to screen the
  population once ($1 - e^{-1}$). It also treats who is screened as a fresh random draw each time.
  This is adequate for continuous ACF; discrete rounds, and people who repeatedly decline, may
  need something else later (section 9).

Each screening algorithm (CXR then Xpert, symptoms then Xpert, Xpert for everyone, and so on) is a
separate set of $(s, k, a)$.

## 6. What drives the benefit of ACF

The ratio of the two hazards at a point is

$$\frac{\lambda_\text{ACF}}{\lambda_\text{passive}} \propto x^{\,k_\text{ACF} - k_\text{passive}}\, \big(a_\text{ACF} + (1 - a_\text{ACF})\,y\big).$$

- $k_\text{ACF} - k_\text{passive}$ is ACF's **early-detection advantage**: how much more ACF finds
  people at low extent, before they would present and before most of their transmission and
  mortality risk. If both curvatures were equal, ACF would be passive detection discounted by
  focus, with no advantage for early disease. This difference is probably the quantity the
  estimated value of ACF depends on most, so it should be informed by data rather than fixed. That
  is why the expectations $k_\text{passive} > 1$ and $k_\text{ACF} < 1$ are priors, not
  constraints.
- With $k_\text{ACF} = 1$ and $a_\text{ACF} = 0$, the ACF shape would be $x\,y$, exactly the
  infectiousness weighting. That would build in the assumption that ACF finds people in
  proportion to how infectious they are, which would largely determine its effect on
  transmission. The separate parameters keep that a result, not an assumption.
- Temperature also matters: if extent waxes and wanes a lot, many people found early would have
  healed anyway (landscape note, section 12).

## 7. Identifiability and calibration

- **Natural history comes from the cohort stage**, which describes untreated disease, so
  detection is added on top of it in the simulation stage without changing what the landscape
  parameters mean.
- **Passive detection**: notifications over time mainly identify $r_\text{passive}(t)$; prevalence
  surveys (the share of prevalent TB that is subclinical, or found by CXR but not by symptoms)
  mainly identify $k_\text{passive}$, because people with low extent accumulate in proportion to
  how rarely they are detected.
- **ACF**: a prevalence survey is in effect a single round of ACF with a known screening
  algorithm. The distribution of the cases it finds across categories (subclinical,
  smear-negative, CXR-only and so on) can inform $k_\text{ACF}$, $a_\text{ACF}$ and
  $s_\text{ACF}$, and the yields of ACF programmes add more. Both depend on mapping the grid to
  observable categories (task B1).
- **Only products can be estimated where a factor is not fixed by the programme**: for example
  $s_\text{passive}$ and the level of $r_\text{passive}(t)$.

## 8. Discretisation

On the grid, each extent column's rate is the average of $x^k$ over the column rather than its
value at the column centre. On a column $[x_\text{lo}, x_\text{hi}]$ of width $1/n$:

$$\overline{g} = \frac{n}{k + 1}\,\big(x_\text{hi}^{\,k+1} - x_\text{lo}^{\,k+1}\big)$$

(`extent_detection_weights`). Focus is linear, so its value at the row centre is also its average.

- For $k = 1$ (and for any linear shape, including the infectiousness weight $x\,y$) the average
  equals the value at the centre.
- Otherwise the cell average integrates the continuous removal term exactly over the cell, so it
  converges faster as the grid is refined; this matters most for $k < 1$, where $x^k$ is steep
  near 0. The same applies to any other rate defined as a function of position.

## 9. Open questions and next steps

1. **Treatment pathway** (task A6): first version in section 4.1. Open: outcomes that change over
   time (tb_macroeconomics used yearly WHO data), the loss of people between diagnosis and
   treatment, and where relapse enters the grid. Both detection processes feed it.
2. **Mapping to observables** (task B1): needed to use prevalence surveys and ACF yields as targets
   for the shape parameters.
3. **Passive detection and focus.** A change of diagnostic over time (smear to Xpert) could appear
   as $a_\text{passive}(t)$ falling below 1 then rising, at the cost of the factors no longer being
   fixed over time.
4. **Screening rounds and repeated non-participation**, if continuous ACF at a constant hazard is
   not adequate.
5. **Time profile of passive detection in each setting**: all settings use tb_macroeconomics'
   anchor years (Vietnam) and the same parameter values for now.

## 10. Decisions at a glance

| Decision | Reason | Rejected alternatives |
|---|---|---|
| Every detection process has hazard $r(t)\,s\,g(x)\,h(y)$ | One form and one implementation for passive and active; separate shapes for each process | Different forms for passive and ACF; a value for each cell |
| Extent and focus act independently (a product) | Few parameters; each factor has a clinical meaning; matches infectiousness | A full function of $(x, y)$ |
| Extent: $x^k$, no floor (not a parameter), curvature free | Nothing to find at minimal pathology; curvature is the early-detection advantage | Linear in extent for every process (no early-detection advantage for ACF); a floor parameter |
| Focus: $a + (1 - a)y$, linear (not a parameter), floor free (1 for passive, 0 for ACF to start) | Extrapulmonary disease is found clinically but rarely by screening | Curvature along focus without evidence for it |
| Different forms on the two axes | Each axis has its own clinical reasons; a shared family would never be used in general | One family $a + (1 - a)z^k$ on both axes |
| No sensitivity parameter for passive detection | Only its product with the rate is estimable; the rate becomes the effective detection rate of the most severe disease | A separate presentation rate and sensitivity |
| Passive scale-up from tb_macroeconomics, without the COVID-19 fall | Historically informed; one shape for all settings for now | Constant rate |
| Treatment outcomes as in tb_macroeconomics, relapse to minimal extent | Same structure as the earlier model | Relapse to a particular focus row |
| Passive detection independent of focus | Presenting for care follows severity; keeps passive separate from test-driven ACF | Weighting passive detection by sputum yield |
| ACF intensity as 1 / time to screen the population once | Programme input, which leaves the sensitivity estimable | Estimating rate and sensitivity together |
| $k_\text{passive} > 1$, $k_\text{ACF} < 1$ as priors | The difference is the main driver of ACF's value, so data should decide it | Fixing them, or constraining their order |
| Cell-averaged shapes on the grid | Exact over each cell; converges for $k < 1$ | Values at cell centres |
