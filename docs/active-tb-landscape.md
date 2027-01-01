# The landscape of untreated active pulmonary TB

This document describes how people with untreated active pulmonary TB move between states of disease, from first
developing macroscopic pathology until they recover or die. Part A describes the model as a continuous process, and the
reasons for its structure. Part B describes how that process is approximated by a compartmental model.

Estimation of the parameters from historical cohorts is described in [`landscape-stage.md`](landscape-stage.md), and the
structures considered and not adopted are in [`alternative-approaches.md`](alternative-approaches.md). Parameter values
and fitted results are not given here. Fixed values and their sources are in `tb_landscape.parameters`, and fitted
results are shown in [`03-LandscapeStage.ipynb`](../notebooks/03-LandscapeStage.ipynb).

---

# Part A. The model

## A1. Purpose and scope

Historical cohorts of people with untreated TB followed two distinct courses. In one group of cohorts, most people died
of TB within ten years, with many deaths in the first year. In the other, deaths were far fewer and accrued slowly.
Tiemersma et al. (2011) mapped these groups to smear-positive and smear-negative disease, and the original studies
mostly called them "open" and "closed" TB. They are called **O** and **C** here, and the cohorts are described in
`landscape-stage.md` ("Data").

The aim is a single model of natural history in which both courses arise from the same process, and which also allows
people to move between them. Four principles guided its structure:

1. **Consistency with the data.** The model must reproduce the mortality of both O and C cohorts.
2. **Consistency with clinical understanding.** Disease can wax and wane, and can become more or less connected to the
   airways over time.
3. **Parsimony.** Structure is included only if it is needed for the first two principles. Some parameters may be poorly
   identified individually, provided that this uncertainty is carried into the results.
4. **Independence from the number of compartments.** The model is defined as a continuous process, so that its
   parameters do not depend on how it is divided into compartments.

The model covers untreated active pulmonary disease, including how it starts and how it ends. It does not cover
infection, progression from infection to active disease, or relapse after recovery. Extrapulmonary disease can be added
as a separate component ([`extrapulmonary-tb.md`](extrapulmonary-tb.md)).

## A2. Two dimensions of disease: extent and focus

A person's disease is described by two coordinates, each from 0 to 1:

- **Extent, $x$**: the amount of macroscopic pathology, from minimal ($x = 0$) to the most far advanced ($x = 1$).
- **Focus, $y$**: the proximity of disease to the airways, from furthest ($y = 0$, the C end) to closest ($y = 1$, the O
  end).

Focus is not a measure of bacillary load. Load is represented by extent, and separating the two allows disease to be
extensive without being close to the airways, or the reverse.

**Units.** The ends of each axis set its length. On extent, these are the edges at which people recover and die
(Section A4). Focus has no such natural markers, so its scale is set by convention: disease is classed as O at or above
$y = 0.5$, the middle of the axis, and as C below it. One unit of focus is therefore twice the distance from the C end
to the boundary between C and O disease. Placing the boundary elsewhere would rescale the movement along focus, rather
than describe a different disease process.

**Tests are observations, not states.** Sputum smear, culture, radiology and symptoms are treated as observations that
depend on a person's position in the landscape. Results from a new type of test therefore require a description of how
that test relates to extent and focus, but no change to the disease process. The boundary between C and O is one such
observation, standing for smear status.

## A3. Movement as drift and diffusion

People move through the landscape under two influences:

- **Drift, $v$**, is the average direction and speed of movement, in axis lengths per year. It can be positive or
  negative. A drift of 1 would carry a person along the full length of the axis in one year.
- **Diffusion, $D$**, is random movement in both directions around that average, in squared axis lengths per year. By
  chance alone, a person moves a typical distance of $\sqrt{2Dt}$ in $t$ years. Diffusion represents the waxing and
  waning of disease, and is the reason that two people in the same state can have different outcomes.

Over a short time $dt$, a person's position changes by

$$dx = v_x\,dt + \sqrt{2 D_x}\,dW_x, \qquad dy = v_y\,dt + \sqrt{2 D_y}\,dW_y,$$

where $dW_x$ and $dW_y$ are independent increments of Brownian motion. The density of people at each point, $p(x, y, t)$,
then follows the corresponding Fokker-Planck (advection-diffusion) equation,

$$\frac{\partial p}{\partial t} = -\frac{\partial (v_x p)}{\partial x} - \frac{\partial (v_y p)}{\partial y}
+ D_x \frac{\partial^2 p}{\partial x^2} + D_y \frac{\partial^2 p}{\partial y^2}.$$

The diffusions can be taken outside the derivatives because neither varies along its own axis (Section A5).

This form was preferred to a separate rate for every transition between compartments for three reasons. The average
direction of disease is separated from its variability, and each has a clinical interpretation. The number of parameters
is small and does not increase with the number of compartments. The parameters also keep the same meaning however the
landscape is divided.

## A4. How disease starts and ends

**Start.** New pulmonary disease starts at minimal extent and at the C end of focus, $(x, y) = (0, 0)$. Disease therefore
begins with little pathology and away from the airways, and reaches the O end only by moving there. This adds no
parameters.

**Death.** People die of TB on reaching the far-advanced edge, $x = 1$. Death is therefore the end point of continued
progression, and needs no separate rate.

**Recovery.** People recover only from minimal extent, $x = 0$. Someone with extensive disease must first regress to
minimal disease, so recovery passes back through the state in which disease began. Residual scarring is not counted as
active pathology.

Unlike the edge at which people die, the edge at which they recover cannot remove everyone who reaches it, because new
disease starts there and would recover at once. Instead, people at minimal extent recover at a finite rate. Expressed as
a flow across the edge per unit of density there, this is

$$\kappa = D_x\,B(\text{Pe}_x), \qquad \text{Pe}_x = \frac{v_x}{D_x}, \qquad B(z) = \frac{z}{e^z - 1}, \quad B(0) = 1.$$

This expression has a direct interpretation. It is the steady flow that would leave $x = 0$ if the axis continued
backwards for one further axis length, with the same drift and diffusion, to a point from which nobody returned. A person
starting active disease is then effectively midway between recovery and death, and the drift determines which is more
likely. The expression behaves as would be expected for recovery:

- with no drift, $\kappa = D_x$, and recovery occurs through waxing and waning alone;
- with strong drift towards recovery, $\kappa$ approaches the speed of that drift, $|v_x|$;
- with strong drift towards death, $\kappa$ approaches zero.

The assumption being made is that recovery from minimal disease is governed by the same drift and diffusion as movement
between other extents, over a distance equal to the length of the axis. It avoids an additional parameter, but means that
recovery cannot vary independently of progression (Section A8).

**Focus.** Nobody enters or leaves through the ends of the focus axis. These are limits to how far from, or close to, the
airways disease can be.

Formally, with $e$ new cases per year, the conditions at the edges are:

| Edge | Condition | Meaning |
|---|---|---|
| $x = 0$ | $v_x p - D_x\,\partial p/\partial x = e\,\delta(y) - \kappa\,p$ | New disease enters at $y = 0$, and people recover (partially absorbing) |
| $x = 1$ | $p = 0$ | Everyone reaching the edge dies (absorbing) |
| $y = 0$ and $y = 1$ | $v_y p - D_y\,\partial p/\partial y = 0$ | Nobody crosses (reflecting) |

## A5. How movement varies across the landscape

### Drift

$$v_x(y) = v_C\,(1 - y) + v_O\,y, \qquad v_y(x) = v_F\,x.$$

**Extent drift varies with focus.** It changes linearly from $v_C$ at the C end to $v_O$ at the O end, and does not change
with extent. Disease at a given focus therefore has its own tendency to progress or regress, which is what allows O and C
disease to have different outcomes. Two parameters are needed because there are two levels of mortality to reproduce. Both
are properties of the ends of the axis, and not of the average person with O or C disease.

**Focus drift varies with extent.** It is zero at minimal extent and changes in proportion to extent, reaching $v_F$ at
$x = 1$. It represents the hypothesis that disease is drawn towards the airways as it becomes more extensive, for example
through cavitation. This is a hypothesis for the data to test: $v_F$ may be positive, zero or negative, and if it is zero
then people move between C and O disease only by diffusion.

These are simplifications of a more general linear form, in which each drift depends on both coordinates:

$$v_x = a_0 + a_y\,y + a_x\,x, \qquad v_y = b_0 + b_x\,x + b_y\,y.$$

| Term | Effect | Included | Reason |
|---|---|---|---|
| $a_0$, $a_y$ | Overall level of extent drift, and its change with focus (equivalent to $v_C$ and $v_O$) | Yes | Needed to reproduce both O and C mortality |
| $b_x$ | Focus drift that grows with extent ($v_F$) | Yes | Allows the extent of disease to affect its proximity to the airways |
| $a_x$ | Progression that speeds up or slows down with extent | No | The mortality data do not require it. It is the first extension to consider |
| $b_0$ | Focus drift even at minimal extent | No | Would move new disease towards the airways before it had progressed, blurring the distinction between C and O courses |
| $b_y$ | Focus drift that depends on focus itself | No | No clear clinical basis |

### Diffusion

**Extent diffusion varies with focus.** It is log-linear in focus, and does not change with extent:

$$\log D_x(y) = (1 - w)\,\log D_C + w\,\log D_O, \qquad w = \frac{y - 0.25}{0.5}.$$

$D_C$ and $D_O$ are the values at the middles of the C and O halves of the axis, $y = 0.25$ and $y = 0.75$ (unlike $v_C$
and $v_O$, which apply at its ends). As Section A6 shows, diffusion sets how quickly disease runs its course. With a single
value, the duration of C disease would be tied to that of O disease, whose many early deaths are the more informative about
timing. The log scale keeps diffusion positive at every focus.

Extent diffusion does not vary with extent for two reasons. Diffusion that varies along its own axis causes people to
accumulate where it is low, which acts as an additional drift that has not been specified. The main clinical reason to
vary it, that far-advanced disease seldom regresses, can instead be represented by drift.

**Focus diffusion, $D_y$, is constant.** It allows people to move between C and O disease, in both directions, regardless of
extent. No relationship is assumed between focus and extent diffusion.

## A6. What the structure implies

**Outcome depends on drift relative to diffusion.** The ratio $\text{Pe}_x = v_x/D_x$ is the **Peclet number** of extent, and
compares how long a person would take to travel the length of the axis by diffusion ($1/D_x$) and by drift ($1/|v_x|$). When
it is close to zero, movement resembles a random walk. When it is large, movement resembles steady travel in the direction
of its sign. $\text{Pe}_y = v_y/D_y$ is the same quantity for focus.

For a person who stays at one focus and has no other cause of death, the probability that new active disease ends in death
from TB depends only on $\text{Pe}_x$ (derivation in the Appendix; similar models are used to describe the outcome and timing of
decisions, Ratcliff and McKoon 2008):

$$P(\text{death}) = \frac{1}{1 + e^{-\text{Pe}_x}}.$$

With no drift, half of people die. Positive values make death more likely, and negative values make recovery more likely.

**Timing depends on diffusion.** If $\text{Pe}_x$ is held constant, doubling $D_x$ doubles the speed of all movement along extent
and halves the duration of disease, without changing who dies. $\text{Pe}_x$ therefore sets the outcome of disease, and $D_x$
sets how quickly that outcome is reached.

**There may be a watershed.** If $v_C$ and $v_O$ have opposite signs, extent drift is zero at

$$y^* = \frac{-v_C}{v_O - v_C}.$$

On one side of this focus, disease tends to regress, and on the other it tends to progress.

**C and O are connected.** All pulmonary disease begins at the C end. It can recover or die without leaving C, or reach O in
either of two ways: by being drawn there as it extends (a positive $v_F$), or by chance ($D_y$). The second also allows O
disease to return to C. These two explanations can produce similar mortality, and observations of people changing between C
and O are needed to distinguish them.

## A7. Parameters

| Symbol | Meaning | Units | Mainly informed by |
|---|---|---|---|
| $v_C$ | Extent drift at the C end of focus | axis/year | Proportion dying in C cohorts |
| $v_O$ | Extent drift at the O end of focus | axis/year | Proportion dying in O cohorts |
| $D_C$ | Extent diffusion at the middle of the C half ($y = 0.25$) | axis²/year | Conversion from C to O; timing of deaths in C cohorts, weakly |
| $D_O$ | Extent diffusion at the middle of the O half ($y = 0.75$) | axis²/year | Timing of deaths in O cohorts |
| $D_y$ | Focus diffusion | axis²/year | Conversion from C to O, and reversion from O |
| $v_F$ | Focus drift at the greatest extent ($x = 1$) | axis/year | Conversion and reversion; the share of patients with O disease |

Disease onset, recovery and death need no further parameters. The drifts are estimated through $\text{Pe}_x$ at $y = 0.25$
and $y = 0.75$, because mortality informs $\text{Pe}_x$ more directly than it informs drift. The data, priors and remaining
problems of identifiability are described in `landscape-stage.md`.

## A8. Limitations and possible extensions

- **Recovery is tied to progression.** Recovery depends on the same drift and diffusion as movement along extent. If data on
  recovery were to conflict with data on mortality, the first extension would be to estimate $\kappa$ separately.
- **Extent drift does not change with extent.** The model cannot represent disease that becomes self-sustaining beyond some
  extent. This would require the term $a_x$ (Section A5).
- **Death occurs only from far-advanced disease.** Early deaths from limited disease, for example from haemoptysis, are not
  represented separately.
- **People with the same disease state have the same prospects.** Differences between people arise from their position and
  from chance, and not from lasting individual characteristics such as immune status.
- **Recovery is final.** Relapse is not represented.
- **Movement along focus is weakly informed.** It relies on few studies, whose definitions of positive bacteriology differ
  from that of O disease used here (`landscape-stage.md`, "Likelihood").

---

# Part B. Implementation

## B1. The grid

The landscape is divided into $m$ rows of focus by $n$ columns of extent, and each cell is one compartment. People move only
to an adjacent cell along one axis at a time.

```
                         extent x  ->   (columns j = 1 ... n)
                   minimal  ------------------------->  far advanced
                 +------+------+------+------+------+------+
 focus y   C end | <- * |      |      |      |      |  ->  | death
   |             +------+------+------+------+------+------+
   |             | <-   |      |      |      |      |  ->  | death
   v             +------+------+------+------+------+------+
 (rows           | <-   |      |      |      |      |  ->  | death
  i = 1 ... m)   +------+------+------+------+------+------+
           O end | <-   |      |      |      |      |  ->  | death
                 +------+------+------+------+------+------+

   *  = start of active disease (first row and column only)
   <- = recovery (first column only)
   -> = death from TB (last column only)
```

The orientation follows the ICE framework (Coussens et al.), with disease furthest from the airways at the top and the
least extensive disease at the left.

| Symbol | Meaning |
|---|---|
| $(i, j)$ | Cell in row $i = 1 \ldots m$ and column $j = 1 \ldots n$ |
| $y_i = (i - \tfrac12)/m$, $x_j = (j - \tfrac12)/n$ | Coordinates of the cell's centre, at which drift and diffusion are evaluated |
| $\text{Pe}_x/n$, $\text{Pe}_y/m$ | Peclet numbers over the width of one cell |

The grid is an approximation to the model in Part A. Differences between grids are errors of approximation, and not
different assumptions about disease.

## B2. Transition rates between cells

The rates of moving between adjacent cells are chosen to reproduce the drift and diffusion of the continuous model. This
section uses extent, with $n$ columns of width $1/n$. Focus is treated in the same way.

**Drift alone.** If people leave each of $n$ compartments at rate $v n$, the mean time to pass through them all is $1/v$
for any $n$. This is the familiar Erlang (linear) chain (Hurtado and Kirosingh 2019). Its variance, $1/(n v^2)$, depends on the number of compartments.
Here, variability is instead specified by $D$, and the grid should add as little as possible.

**Diffusion alone.** Equal movement in both directions adds variability without changing the average position. With rate $r$
in each direction, there are $2r$ jumps per year, each adding $1/n^2$ to the variance of position. The continuous model
requires this variance to grow at $2D$ per year, so $r = D n^2$
(Erban, Chapman and Maini 2007).

**Drift and diffusion together.** The rate to the right must exceed the rate to the left by $v n$. Neither rate may be
negative, because a negative rate would move people in proportion to the number in the wrong compartment. The same formula
must also hold for either direction of drift, because this can differ between rows and between parameter values. Four
formulae (discretisation schemes) were compared, with $v^+ = \max(v, 0)$ and $v^- = \max(-v, 0)$:

| Scheme | Rate right | Rate left | Rates valid when | Effective diffusion, relative to $D$ |
|---|---|---|---|---|
| Even split | $D n^2 + v n/2$ | $D n^2 - v n/2$ | $\lvert\text{Pe}_x\rvert/n \le 2$ | 1 |
| Drift added to the right only | $D n^2 + v n$ | $D n^2$ | $\text{Pe}_x/n \ge -1$ | $1 + \text{Pe}_x/2n$ |
| Upwind | $D n^2 + v^+ n$ | $D n^2 + v^- n$ | Always | $1 + \lvert\text{Pe}_x\rvert/2n$ |
| **Scharfetter-Gummel (used here)** | $D n^2\,B(-\text{Pe}_x/n)$ | $D n^2\,B(\text{Pe}_x/n)$ | Always | $\dfrac{\text{Pe}_x}{2n}\coth\dfrac{\text{Pe}_x}{2n}$ |

The Scharfetter-Gummel scheme (Scharfetter and Gummel 1969) is used on both axes, for three reasons:

- **Its rates are valid and smooth for any drift and diffusion.** The difference between the two is exactly $v n$, because
  $B(-z) = B(z) + z$. Upwind rates (Patankar 1980) have a kink where drift changes sign, which disrupts
  gradient-based sampling.
- **It is exact for steady flow.** The rates are those of the continuous model between two points with constant drift and
  diffusion, so the probability of death in Section A6 is reproduced on any grid.
- **It adds little variability when movement across one cell is mainly random.** The additional diffusion is then a fraction
  of about $(\text{Pe}_x/n)^2/12$ of $D$. When drift dominates at the scale of a cell, it approaches that of the upwind
  scheme, $\lvert v\rvert/2n$. Very low diffusion therefore cannot be resolved on a coarse grid.

As diffusion tends to zero, the rates tend to $v^+ n$ and $v^- n$. The rates for focus are computed in the equivalent form
$a\coth(a/b) \pm a$, with $a = v_y m/2$ and $b = D_y m^2$, which remains finite when $D_y = 0$.

## B3. Onset, recovery and death on the grid

**Onset** is into the first row and column. On a grid, disease therefore starts at the centre of this cell,
$(1/2n, 1/2m)$, and approaches $(0, 0)$ as the grid is refined.

**Death** is the ordinary rightward movement, continued out of the last column.

**Recovery** is the flow $\kappa$ of Section A4, applied to the first column. This column has width $1/n$, so if it holds a
proportion $N_1$ of people, the density there is $n N_1$ and the flow out is $\kappa n N_1$. The rate of recovery from the
first column is therefore

$$\kappa\,n = D_x\,n\,B(\text{Pe}_x).$$

The rate increases with $n$ because a narrower column holds fewer people, and each spends less time in it (Erban and
Chapman 2007). The two simpler choices do not converge as the grid is refined:

- **A constant rate from the first column.** As the column narrows, people spend less time in it, and fewer recover.
- **The ordinary leftward movement, continued out of the first column.** This rate, $D_x n^2\,B(\text{Pe}_x/n)$, increases
  with $n^2$, so on a fine grid nearly everyone would recover immediately after onset.

The recovery rate used is the same Scharfetter-Gummel flow, taken over one axis length instead of over the width of one
cell. For $n = 1$ the two are identical.

## B4. Rates from each cell

From cell $(i, j)$, with $v_x$, $D_x$ and $\text{Pe}_x$ evaluated at $y_i$, and $v_y$ and $\text{Pe}_y$ at $x_j$:

| Movement | Rate per year | Applies to |
|---|---|---|
| Greater extent (right) | $D_x n^2\,B(-\text{Pe}_x/n)$ | All columns except the last |
| Lesser extent (left) | $D_x n^2\,B(\text{Pe}_x/n)$ | All columns except the first |
| Towards the O end (down) | $D_y m^2\,B(-\text{Pe}_y/m)$ | All rows except the last |
| Towards the C end (up) | $D_y m^2\,B(\text{Pe}_y/m)$ | All rows except the first |
| Recovery | $D_x n\,B(\text{Pe}_x)$ | First column |
| Death from TB | $D_x n^2\,B(-\text{Pe}_x/n)$ | Last column |

## B5. Choice of grid

The parameters are defined by the continuous model, so their meaning does not depend on the grid. The values that best fit
the data do, because the error of approximation differs between grids:

- **Outcomes along one row are exact** on any grid, but the timing of deaths is approximate on coarse ones.
- **Disease starts further along both axes** on a coarse grid (Section B3). This matters most for focus, because disease then
  starts closer to O.
- **The grid adds diffusion** where drift is strong relative to diffusion (Section B2).

Fitted parameters absorb part of this error. Estimates should therefore be used on the grid on which they were made, and a
different grid needs its own fit. The sensitivity of results to the grid is assessed by refitting
(`landscape-stage.md`, "Coarser grids").

## B6. Code

The landscape is implemented in `src/tb_landscape/tb_landscape/active_course.py` using
[summer4](https://github.com/monash-emu/summer4), and tested in `tests/test_active_course.py`.
[`01-ActiveLandscape.ipynb`](../notebooks/01-ActiveLandscape.ipynb) illustrates its behaviour at arbitrary parameter values.

| Symbol | Name in code |
|---|---|
| $v_C$, $v_O$ | `extent_drift_closed`, `extent_drift_open` |
| $D_C$, $D_O$ | `extent_diffusion_closed`, `extent_diffusion_open` |
| $D_y$ | `focus_diffusion` |
| $v_F$ | `focus_drift` |

| Movement | Name of flow |
|---|---|
| Greater and lesser extent | `extent_right`, `extent_left` |
| Towards the O and C ends | `focus_down`, `focus_up` |
| Recovery and death from TB | `healing`, `tb_death` |

**Solver.** The rates of diffusion increase with $n^2$ and $m^2$, so fine grids are numerically stiff. summer4's default
adaptive solver (Tsit5) is suitable for coarse grids, and an implicit solver such as Diffrax's `Kvaerno5` for fine ones.
`solver="tsit5"` without tolerances takes fixed steps and is unstable at these rates. The landscape stage does not use a
differential equation solver, because its model is linear and can be solved exactly (`landscape-stage.md`, "Each cohort's
curve").

---

## Appendix: probability of death at a fixed focus

Let $u(x)$ be the probability that a person at extent $x$ eventually dies of TB, with constant drift $v$ and diffusion $D$,
and no movement along focus. It satisfies

$$D\,u'' + v\,u' = 0,$$

with $u(1) = 1$ where people die. Where they recover, the condition is $D\,u'(0) = \kappa\,u(0)$, with
$\kappa = D\,B(\text{Pe}_x)$ and $\text{Pe}_x = v/D$. The general solution is $u(x) = A + C\,e^{-\text{Pe}_x\,x}$, and the
two conditions give

$$u(0) = \frac{v/\kappa}{1 + v/\kappa - e^{-\text{Pe}_x}}.$$

Since $v/\kappa = \text{Pe}_x/B(\text{Pe}_x) = e^{\text{Pe}_x} - 1$, this simplifies to
$u(0) = 1/(1 + e^{-\text{Pe}_x})$.

The same result follows from the interpretation of recovery in Section A4. A person who starts midway along an axis of
length 2, and leaves at either end, reaches the upper end with probability
$(1 - e^{-\text{Pe}_x})/(1 - e^{-2\text{Pe}_x}) = 1/(1 + e^{-\text{Pe}_x})$.

## References

- Coussens AK et al. The ICE framework for classifying TB states. *Orientation of the grid.*
- Erban R, Chapman SJ (2007). Reactive boundary conditions for stochastic simulations of reaction-diffusion processes.
  *Physical Biology* 4:16. *Partially absorbing edges, and why their rate scales with the number of cells.*
- Erban R, Chapman SJ, Maini PK (2007). A practical guide to stochastic simulations of reaction-diffusion processes.
  arXiv:0704.1908. *Diffusion as jumps between compartments.*
- Hurtado PJ, Kirosingh AS (2019). Generalizations of the linear chain trick. *Journal of Mathematical Biology*. *Erlang
  chains.*
- Patankar SV (1980). *Numerical Heat Transfer and Fluid Flow*. *The upwind scheme and the Peclet number.*
- Ratcliff R, McKoon G (2008). The diffusion decision model: theory and data for two-choice decision tasks. *Neural
  Computation* 20:873. *Drift and diffusion between two end points, fitted to outcomes and their timing.*
- Scharfetter DL, Gummel HK (1969). Large-signal analysis of a silicon Read diode oscillator. *IEEE Transactions on Electron
  Devices* 16:64. *The discretisation scheme.*
- Tiemersma EW et al. (2011). *PLoS ONE*. *Untreated smear-positive and smear-negative TB.*
