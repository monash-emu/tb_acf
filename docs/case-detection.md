# Case detection on the active-TB landscape

**Status:** agreed design, not yet implemented. It covers the detection part of tasks A6 (passive
case detection) and B4 (how screening tools see the grid) in `TASKS.md`.

This note describes how people leave the active-TB landscape (`docs/active-tb-landscape.md`) by
being diagnosed, either through passive case detection (people presenting for care) or through
active case-finding (ACF, screening). Both processes use one functional form. This note records
that form, the reasons for it and what is still open.

---

## 1. Scope

In scope:

- the rate at which a person in each part of the landscape is detected, for passive detection and
  for ACF;
- how that rate changes over time.

Out of scope here (section 9):

- where detected people go (treatment, its outcomes, relapse);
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
| $s_p \in [0, 1]$ | Maximum sensitivity: the probability of detection, per contact with the process, at far-advanced airway disease $(x, y) = (1, 1)$ | probability |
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
- **It matches infectiousness**, which is also a product, $\beta_0\,x\,y$ (landscape note,
  section 13).

What it cannot express is an effect of focus that changes with extent (for example, CXR picking up
extrapulmonary disease only when it is far advanced). There is no case yet where this matters
enough to justify the extra parameters.

## 3. One shape family for both axes

Both factors use the same two-parameter family on $[0, 1]$:

$$\varphi(z;\, a, k) = a + (1 - a)\, z^k, \qquad a \in [0, 1],\; k > 0,$$

so $\varphi(1) = 1$, $a$ is the value at the low end of the axis (the floor), and $k$ is the
curvature: $k > 1$ keeps the rate low until $z$ is large, $k < 1$ brings it up quickly from the
low end. Then

$$g_p(x) = \varphi(x;\, a_{x,p}, k_{x,p}), \qquad h_p(y) = \varphi(y;\, a_{y,p}, k_{y,p}).$$

**The axes differ only in which parameters are fixed, not in their functional form.** For now:

| | Floor $a$ | Curvature $k$ | Reason |
|---|---|---|---|
| Extent, $g$ | $a_x = 0$ for every process | free ($k_p$) | At minimal pathology there is nothing to find, by any method. How quickly detection rises with extent is the main difference between passive detection and ACF (section 6). |
| Focus, $h$ | free ($a_p$) | $k_y = 1$ for every process | Severe extrapulmonary disease ($y = 0$) is found by some processes (clinical diagnosis) and not others (sputum-based screening), so the floor matters. There is no evidence yet about curvature along focus. |

So in practice $g_p(x) = x^{k_p}$ and $h_p(y) = a_p + (1 - a_p)\,y$. Either fixed parameter can be
freed later without changing the form.

## 4. Passive case detection

$$\lambda_\text{passive}(x, y, t) = r_\text{passive}(t)\; x^{k_\text{passive}}.$$

- **Focus has no effect ($a_\text{passive} = 1$).** Presenting for care is driven by how much
  disease a person has (symptoms, severity), not by where it is. Severe extrapulmonary disease
  ($x = 1$, $y = 0$) is diagnosed clinically. In practice laboratory tests that work better on
  sputum are part of passive diagnosis, so the true $h_\text{passive}$ probably rises somewhat with
  focus. Keeping it flat for now keeps passive detection clearly separate from ACF, which depends
  strongly on test results and so on focus.
- **Detection rises slowly with extent at first ($k_\text{passive}$, prior centred above 1).**
  Care-seeking is closer to a symptom threshold than to a straight line: with $k = 1$, a person at
  $x = 0.1$ would be detected at 10% of the far-advanced rate, which is probably too high for
  subclinical disease. This is the continuous version of tb_macroeconomics' rule that only clinical
  disease is detected passively.
- **$s_\text{passive}$ is absorbed into $r_\text{passive}(t)$**, since only the product can be
  estimated. So $r_\text{passive}(t)$ is the detection rate for far-advanced disease, *not* the
  average rate over everyone with TB. The case detection rate (CDR) becomes a model output that
  depends on where people are on the grid. Priors carried over from tb_macroeconomics need
  reinterpreting with this in mind.
- **Time profile.** $r_\text{passive}(t)$ follows a historically informed scale-up, as in
  tb_macroeconomics (`tb_macro.health_system.add_detection`): zero before programmatic TB
  control, then a cosine-smoothed curve through anchor years to a current rate
  (`detect_rate_current`), with each earlier anchor a multiple of the next one, plus any
  temporary falls (COVID-19). The anchor years and events are specific to each setting and are
  still to be chosen.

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
  detection is added on top of it in the sim stage without changing what the landscape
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

On the grid, each cell's rate should be the average of the shape over the cell rather than its
value at the cell centre. For a power $z^k$ on a cell $[z_\text{lo}, z_\text{hi}]$ of width $1/n$:

$$\overline{\varphi} = a + (1 - a)\,\frac{n}{k + 1}\,\big(z_\text{hi}^{\,k+1} - z_\text{lo}^{\,k+1}\big).$$

- For $k = 1$ (and for any linear shape, including focus and the infectiousness weight $x\,y$)
  this equals the value at the centre, so nothing changes.
- For $k < 1$, $z^k$ is steep near 0, so the centre value converges slowly as the grid is
  refined; the cell average integrates the continuous removal term exactly over the cell.
  The same applies to any other rate defined as a function of position.

## 9. Open questions and next steps

1. **Treatment pathway** (task A6): where detected people go (treatment success, failure, death on
   treatment, relapse), the loss of people between diagnosis and treatment, and notifications as
   an output. Both detection processes feed it.
2. **Mapping to observables** (task B1): needed to use prevalence surveys and ACF yields as targets
   for the shape parameters.
3. **Passive detection and focus.** A change of diagnostic over time (smear to Xpert) could appear
   as $a_\text{passive}(t)$ falling below 1 then rising, at the cost of the factors no longer being
   fixed over time.
4. **Screening rounds and repeated non-participation**, if continuous ACF at a constant hazard is
   not adequate.
5. **Time profile of passive detection in each setting**: anchor years and events.

## 10. Decisions at a glance

| Decision | Reason | Rejected alternatives |
|---|---|---|
| Every detection process has hazard $r(t)\,s\,g(x)\,h(y)$ | One form and one implementation for passive and active; separate shapes for each process | Different forms for passive and ACF; a value for each cell |
| Extent and focus act independently (a product) | Few parameters; each factor has a clinical meaning; matches infectiousness | A full function of $(x, y)$ |
| Same family $a + (1 - a)z^k$ on both axes | One form; the axes differ only in which parameters are fixed | Different functional forms for extent and focus |
| Extent: floor 0, curvature free | Nothing to find at minimal pathology; curvature is the early-detection advantage | Linear in extent for every process (no early-detection advantage for ACF) |
| Focus: linear, floor free (1 for passive, 0 for ACF to start) | Extrapulmonary disease is found clinically but rarely by screening | Curvature along focus without evidence for it |
| Passive detection independent of focus | Presenting for care follows severity; keeps passive separate from test-driven ACF | Weighting passive detection by sputum yield |
| ACF intensity as 1 / time to screen the population once | Programme input, which leaves the sensitivity estimable | Estimating rate and sensitivity together |
| $k_\text{passive} > 1$, $k_\text{ACF} < 1$ as priors | The difference is the main driver of ACF's value, so data should decide it | Fixing them, or constraining their order |
| Cell-averaged shapes on the grid | Exact over each cell; converges for $k < 1$ | Values at cell centres |
