# Untreated active TB as a drift-diffusion landscape

**Status:** agreed design implemented in `src/tb_acf/tb_acf/active_course.py`
(see "Implementation" in section 13). It answers tasks B2 and B3 (entry) in `TASKS.md` and part of B1.

This note describes how people move through the **active** stage of the model according to 
the natural history of undetected TB, from the moment they develop macroscopic pathology 
until they either recover or die. It records each choice we made and the reason for it, 
including the alternatives we tried and rejected.

---

## 1. Scope

In scope:

- movement within the active stage for untreated disease;
- how people enter the active stage (from the incipient stage) and leave it (healing or TB death).

Out of scope here (see section 13):

- case detection, treatment and other health-system pathways;
- the latency and incipient compartments;
- where the historical cohorts start on the grid;
- how grid cells map to things that can be observed (smear, culture, CXR, symptoms);
- the exact form of infectiousness.

## 2. Principles

In order:

1. **Be true to the calibration data.** In particular, the model must reproduce two very
   different kinds of historical cohort of untreated TB (Ragonnet et al. data, in `data/`):

   | Cohorts | Number | Median cumulative TB deaths |
   |---|---|---|
   | Smear-positive | 41 | 41% at 1 year, 55% at 5 years, 71% at 10 years |
   | Smear-negative | 19 | 5% at 2 years, 14% at 5 years, 22% at 10 years |

   Later, it will also need to reproduce prevalence surveys by disease category.
2. **Parsimony.** Some parameters may not be identifiable. This is acceptable as long as the
   model is able to capture the calibration data and the estimated effect of interventions 
   (especially active case-finding) is robust.
3. **Respect clinical understanding.** The approach should respect some limited but well understood
   key aspects of the clinical understanding of TB, including:
   - disease follows different **pathways** or trajectories
     (for example, extrapulmonary, and indolent or aggressive pulmonary disease);
     this requires limiting the degree to which pathways merge into one another;
   - disease can wax and wane;
   - severe extrapulmonary disease is uncommon but does occur (for example, miliary TB), while
     severe pulmonary (cavitary) disease is more common.
4. **The number of compartments is not part of the model.** The design defines a continuous
   landscape. The number of compartments is only a numerical resolution, which can be increased
   without changing what the parameters mean.

## 3. The two dimensions

Active TB is described by two coordinates, each scaled to $[0, 1]$:

- **Extent, $x$**: the amount, or load, of macroscopic pathology. $x = 0$ is minimal pathology and
  $x = 1$ is far-advanced disease.
- **Focus, $y$**: how "pulmonary" the disease is, meaning its proximity to the airways.
  $y = 0$ is the extrapulmonary end and $y = 1$ the airway end. Focus is deliberately *not* a measure
  of bacillary load; extent carries the load.

Because infectiousness needs both access to the airways and load, it will depend on both
coordinates (section 13).

### Layout and notation

The grid is **$m$ rows (focus) by $n$ columns (extent)**. This orientation follows the diagram of the ICE
framework (Coussens et al.):

- non-infectious (extrapulmonary) is at the top and infectious (airway) at the bottom;
- subclinical (minimal extent) is on the left and clinical (advanced extent) on the right.

Stratifying by focus before extent produces this orientation.

```
                      extent x  ->   (columns j = 1 ... n)
                minimal / subclinical  --------->  far advanced / clinical
              +------+------+------+------+------+------+
  row 1   EP  | <- ^ |      |      |      |      |  ->  | death
              +------+------+------+------+------+------+
 focus y      | <- ^ |      |      |      |      |  ->  | death
    |         +------+------+------+------+------+------+
    v         | <- ^ |      |      |      |      |  ->  | death
 (rows        +------+------+------+------+------+------+
  i = 1 ... m)| <- ^ |      |      |      |      |  ->  | death
  row m  airway+------+------+------+------+------+------+

   ^  = progression from infection (column 1 only)
   <- = healing (out of column 1 only)
   -> = TB death (out of column n only)
   top and bottom edges are walls: nobody leaves the active stage through them
```

| Symbol | Meaning |
|---|---|
| $x \in [0,1]$, $y \in [0,1]$ | Extent and focus coordinates |
| $m$, $n$ | Number of focus rows and extent columns |
| $(i, j)$ | Cell in row $i = 1 \ldots m$ and column $j = 1 \ldots n$ |
| $y_i = (i - \tfrac12)/m$, $x_j = (j - \tfrac12)/n$ | Cell centres |
| $v^+ = \max(v, 0)$, $v^- = \max(-v, 0)$ | Positive and negative parts of a signed drift $v$ (exactly one is non-zero) |
| $B(z) = z/(e^z - 1)$, $B(0) = 1$ | Bernoulli function, used by the Scharfetter-Gummel rates; $B(-z) = B(z) + z$ |

## 4. The central idea: drift and diffusion

Each person is considered to occupy a point $(x, y)$ that moves through the landscape under two influences:

- **Drift ($v$)**: a signed average speed, in complete disease axis-lengths per year.
  For example, a value of one would imply that people transition across the complete disease 
  spectrum over the course of one year on average.
- **Diffusion ($D$)**: random back-and-forth movement around that average, also in axis-lengths
  squared per year. It is the "temperature" of the system. By chance alone, a person wanders
  about $\sqrt{2 D t}$ axis-lengths in $t$ years. Diffusion is what lets disease wax and wane, and
  what lets two people on the same pathway end differently.

In continuous form, over a short time $dt$:

$$dx = v_x\,dt + \sqrt{2 D_x}\,dW_x, \qquad dy = v_y\,dt + \sqrt{2 D_y}\,dW_y,$$

where $dW_x$ and $dW_y$ are independent random increments (Brownian motion).

**Why model it this way rather than with a free rate for every transition:**

- **The parameters are interpretable.** The *net* direction of movement (drift) is specified
  separately from how much movement there is (temperature). Net movement is what the data
  constrain most directly.
- **The number of parameters does not grow with the number of compartments.** Rates come from a
  few linear functions of position, never from cell-by-cell values.
- **The model does not depend on the grid.** The parameters keep their meaning (per-year units)
  whatever $m$ and $n$ are, so the grid size is a numerical choice (section 11).

### 4.1 From drift and diffusion to compartment rates

On the grid, people can only move to an adjacent cell: left or right on extent, up or down on
focus. There are no diagonal moves. Each move has a rate chosen so that the grid reproduces $v$
and $D$. Using extent ($n$ columns, width $1/n$) as the example:

- **Drift alone is an Erlang chain.** If people move right at rate $v n$ from each of $n$
  compartments, the mean time to cross all of them is $n \times 1/(v n) = 1/v$, whatever $n$ is.
  So the drift part of a rate scales with $n$.
- **Diffusion adds equal jumps in both directions** at rate $D n^2$. Because the jumps are equal,
  they add spread but no net movement. They scale with $n^2$ because random steps partly cancel:
  wandering a given distance by chance takes about $(\text{number of cells})^2$ jumps.
  To see this, match the spread to the continuous model, in which the variance of position grows at
  $2D$ per year. (The 2 is just the convention by which $D$ is defined, from the diffusion equation
  $\partial p/\partial t = D\,\partial^2 p/\partial x^2$. It does not mean that moves alternate:
  variance is the mean *squared* displacement, so every independent jump adds the same amount,
  whichever way it goes.) A jump at rate $r$ in each direction moves a person $\pm h$, with $h = 1/n$. Each
  jump adds $h^2$ to the variance, and jumps happen at total rate $2r$, so the variance grows at
  $2 r h^2$. Setting $2 r h^2 = 2D$ gives $r = D/h^2 = D n^2$. For example, with $D = 0.05$, the
  spread after one year should be $\sqrt{2 D} \approx 0.32$. At $n = 10$ there are 10 jumps a year
  of 0.1 each, and $\sqrt{10} \times 0.1 = 0.32$. At $n = 20$ there are 40 jumps of 0.05 each, and
  $\sqrt{40} \times 0.05 = 0.32$. Halving the cell width doubles the jumps needed for drift but
  quadruples those needed for diffusion.
- **Drift and diffusion are combined by the Scharfetter-Gummel scheme.** With the grid Peclet
  number $\text{Pe}_n = v/(D n)$:

$$\text{rate right} = D n^2\,B(-\text{Pe}_n), \qquad \text{rate left} = D n^2\,B(\text{Pe}_n).$$

Since $B(-z) = B(z) + z$, the difference is exactly $v n$, so the drift is reproduced exactly. Both
rates are positive for any $v$ and $D$, and smooth in $v$. With no drift both are $D n^2$; with
strong drift the rate against it falls towards zero and the rate with it approaches $v n$. The
scheme is exact for constant drift between two cells (Scharfetter & Gummel 1969).

Two simpler schemes were used or considered first. Splitting the drift evenly between the two
directions ($D n^2 \pm v n/2$) gives a negative (invalid) rate whenever $|v| > 2 D n$, which
happens on coarse grids with strong drift. The upwind scheme ($D n^2 + v^\pm n$, adding drift only
in the direction it points) is always valid, but adds extra spread of about $|v|/(2n)$ on coarse
grids. It also has a kink where $v$ crosses zero, and with $v_x$ varying by row, the model's
likelihood had a kink at every value of $v_\text{high}$ that put one row's drift at zero. Those
gradient jumps made NUTS diverge; the Scharfetter-Gummel rates removed them. The focus drift
$c\,x$ is never negative, so focus moves keep the upwind form, which has no kink there.

## 5. Edges: entry, healing and death

| Edge | What happens | Rate out of the edge cell |
|---|---|---|
| Left edge of extent | Entry from the incipient stage is into column 1. Healing leaves from column 1. Nobody wanders through the edge. | Healing: $D_x n\,B(v_x/D_x)$ |
| Right edge of extent | Death. This is the ordinary rightward move continued off the grid. | Death: $D_x n^2\,B(-\text{Pe}_n)$ (same as the rightward rate) |
| Top and bottom edges of focus | Walls: nobody leaves the active stage through them. | None |

**Healing and death need no parameters of their own.** Both follow from the extent drift and
diffusion.

### 5.1 Why entry and healing are both in column 1

Clinically, active disease starts with minimal macroscopic pathology. Someone who becomes severely
ill and then recovers comes back down to minimal *active* pathology and leaves where they came
in. (Their scarring and residual damage are not active pathology.) So entry is into the lowest
extent column, whatever $n$ is, and healing is only from that column.

### 5.2 Why the healing rate is $D_x n\,B(v_x/D_x)$

There are two obvious ways to define healing from column 1, and neither can be generalised to any value of n:

1. **Healing as the ordinary leftward move off the grid** ($D_x n^2 + v_x^- n$). This rate grows
   with $n^2$. On a fine grid, new entrants sitting next to the exit heal almost at once.
2. **A fixed healing rate from column 1.** Column 1 gets narrower as $n$ grows, so people spend
   less time in it on each visit and heal less. With an ordinary rate, the model's behaviour then
   changes with the grid.

The amount of healing stays fixed only if the rate grows **in proportion to $n$**. Column 1 holds
a share of people proportional to its width $1/n$, so the exit rate must scale with $n$ to keep
the healing flux the same. This is a "partially absorbing" boundary (Erban & Chapman 2007).

The ordinary leftward rate is $D_x n^2 B(v_x/(D_x n))$: the Scharfetter-Gummel flux across one
cell, of width $1/n$. The healing rate is that flux taken across a unit length instead, divided by
the cell width: $D_x n\,B(v_x/D_x)$. On a one-column grid ($n = 1$) it equals the ordinary leftward
rate exactly. So it is the "end of the rate landscape" in a form that does not depend on the grid,
and it adds no parameter. With no drift it is $D_x n$; with drift towards healing it approaches
$v_x^- n$; with drift away from healing it falls towards zero.

(Under the earlier upwind scheme the healing rate was $(D_x + v_x^-)\,n$, the leftward rate with
one power of $n$ removed from its diffusion part. It has a kink at $v_x = 0$ and heals more at
any non-zero drift: the two agree at $v_x = 0$, the gap grows to $D_x n$ in either tail, and at
$v_x/D_x = 0.6$ the upwind rate is 37% higher.)

The caveat is that healing is now tied to the same parameters as progression. Section 12 discusses
what that implies for identifiability.

### 5.3 Why death is the ordinary rightward move

Nobody enters at the right edge, so the problem of section 5.2 does not arise there. Death is
simply continued progression off the grid. A separate death rate out of column $n$ (which would
also need to scale with $n$) would add a parameter that lets far-advanced disease linger before
death. A single parameter already fits the shape of the cohort curves, so it is not included.

### 5.4 Evidence: alternatives tested

We tested the options on a single extent axis, with entry into column 1, using the upwind scheme (the first three rows), then repeated the adopted treatment with the Scharfetter-Gummel rates.
The results are the probability of eventually dying and the mean time spent in the active stage.

| Edge treatment | Parameters | P(death) at $n$ = 3 / 12 / 96 | Mean duration (yr) at $n$ = 3 / 12 / 96 |
|---|---|---|---|
| Healing = ordinary leftward move off the edge | $v = 0.3$, $D = 0.03$ | 0.77 / 0.50 (n = 10) / 0.11 (n = 80) | falls with $n$ |
| Fixed rate 1/yr from columns 1 and $n$ | $v = 0.3$, $D = 0.06$ | 0.48 / 0.77 / 0.96 | 1.5 / 4.5 / 21.8 |
| Rate $\kappa n$ from columns 1 and $n$ | $v = 0.3$, $D = 0.06$, $\kappa = 0.3$ | 0.500 / 0.500 / 0.500 | 1.67 / 1.67 / 1.67 |
| Upwind: healing $(D + v^-)n$, death by rightward move | $v = 0.1$, $D = 0.05$ | 0.718 / 0.704 / 0.699 | 4.37 / 4.07 / 3.98 |
| Upwind | $v = 0.3$, $D = 0.03$ | 0.910 / 0.909 / 0.909 | 2.73 / 2.73 / 2.73 |
| Upwind | $v = -0.1$, $D = 0.1$ | 0.267 / 0.237 / 0.227 | 2.21 / 1.77 / 1.64 |
| **Adopted:** Scharfetter-Gummel, healing $D n B(v/D)$, death by rightward move | $v = 0.1$, $D = 0.05$ | 0.881 / 0.881 / 0.881 | 6.13 / 5.31 / 5.04 |
| **Adopted** | $v = 0.3$, $D = 0.03$ | 1.000 / 1.000 / 1.000 | 3.29 / 3.12 / 3.02 |
| **Adopted** | $v = -0.1$, $D = 0.1$ | 0.269 / 0.269 / 0.269 | 2.74 / 2.13 / 1.96 |

Two other options were considered and rejected:

- **A healing rate that fades with extent.** This doesn't depend on the grid, but it lets people
  heal from moderately extensive disease, which conflicts with section 5.1.
- **Entry into and healing from a band defined as a fixed fraction of the axis** (for example, the
  lowest third). This doesn't depend on the grid either, but "the lowest state" should be the
  lowest column, not a proportion of the axis.

## 6. The drift landscape

### 6.1 Adopted form

$$v_x(y) = v_\text{low}\,(1 - y) + v_\text{high}\,y, \qquad v_y(x) = c\,x.$$

- **Extent drift varies by row and is constant along a row.** It is a straight line between
  $v_\text{low}$ at the extrapulmonary end of the focus axis ($y = 0$) and $v_\text{high}$ at the
  airway end ($y = 1$). Each row therefore has its own fate and speed, and **this is what creates
  pathways**. Typically $v_\text{low} < 0$, so rows near the top tend to heal, and
  $v_\text{high} > 0$, so rows near the bottom tend to progress to death.
- **Focus drift varies by column and is constant down a column.** It is zero at minimal extent and
  grows with extent: the more extensive the disease, the stronger the pull towards the airways.
  This is what concentrates prevalence down the diagonal of the grid.

$v_\text{low}$ and $v_\text{high}$ are deliberately named generically. They are the values of the
line at the ends of the axis, not the drift of "the extrapulmonary group". A clinical category such
as extrapulmonary disease is a band of rows (roughly the top fifth; see section 8), and its
average drift lies partway along the line.

### 6.2 The principle: each drift depends only on the *other* coordinate

The fully general linear version makes each drift a plane in both coordinates, which is six
parameters:

$$v_x = a_0 + a_y\,y + a_x\,x, \qquad v_y = b_0 + b_x\,x + b_y\,y.$$

We keep three of them:

| Term | Effect | Decision | Reason |
|---|---|---|---|
| $a_0$, $a_y$ (equivalently $v_\text{low}$, $v_\text{high}$) | Rows differ in fate and speed | **Keep both** | The slope makes rows differ. The intercept sets the overall level, and so where the watershed between healing and dying rows falls (section 10). With $a_0 = 0$, every row's drift is $\ge 0$ and its P(death) is $\ge 0.5$. That cannot reproduce the smear-negative cohorts (22% dead at 10 years). There are two separate fatality targets, so the line needs two degrees of freedom. |
| $b_x$ ($= c$) | Pull towards the airways grows with extent | **Keep** | Without it, prevalence piles up in the slow, healing rows at low extent rather than lying down the diagonal (section 10). |
| $b_0$ | Pull towards the airways even at minimal extent | **Fix at 0** | Everyone enters in column 1. A non-zero $b_0$ would move new entrants between rows before their disease has done anything, which undermines pathway persistence exactly where it matters most. In a test with a uniform focus drift, extrapulmonary entrants ($y = 0.05$) were at a mean focus of about 0.6 by the time they died. |
| $a_x$ | Extent drift changes along a row (accelerating progression, or a "healing basin" at low extent with runaway disease beyond it) | **Drop for now. First candidate to add back.** | Biologically appealing, and possibly relevant to case-finding (finding cases while they are still in the basin). But one parameter already fits the shape of the cohort curves, so no current data call for it. |
| $b_y$ | Pull towards the airways grows with focus itself (extrapulmonary disease converts more slowly than low-pulmonary disease progresses) | **Drop** | No firm clinical basis, and the requirements in section 2 are met without it. |

### 6.3 Why not just slow focus diffusion?

Slow diffusion on focus, together with entry spread across focus, keeps people on their pathway.
But it cannot by itself produce diagonal prevalence or pathways with different outcomes. Rows need
different extent drifts ($v_\text{low} \ne v_\text{high}$), and the diagonal needs $c$.

## 7. Diffusion: two constants

$D_x$ and $D_y$ are each **constant over the whole grid**, and they are **different from each
other**.

- **Different:** extent waxes and wanes relatively quickly, while pathways persist. In the
  illustrative runs, $D_x = 0.05$ and $D_y = 0.003$ per year. With $D_y = 0.003$, a person wanders
  only about $\sqrt{2 \times 0.003 \times 3} \approx 0.13$ of the focus axis by chance over a
  3-year episode.
- **Constant:**
  - The main clinical reason to vary diffusion (more waxing and waning in minimal disease than in
    advanced cavitary disease) is already handled by drift. Spontaneous regression from advanced
    airway disease is rare because drift in those rows is strongly to the right.
  - Diffusion that varies with position has a technical cost. People accumulate where diffusion
    is low, which creates an apparent drift nobody specified, and the result depends on exactly
    how the diffusion term is discretised.
  - Diffusion is the least identified quantity in the model (section 12). Letting it vary would
    make that worse.

A further simplification is possible if needed: $D_y = 0$. Rows would then change only through the
pull towards the airways, which grows with extent, and never back towards the extrapulmonary end.
This is kept as a fallback in case $D_y$ is not identified.

## 8. Entry across focus: uniform

New cases enter column 1 spread **uniformly across the focus rows** ($1/m$ per row). This adds no
parameters.

- **It does not depend on the grid.** A uniform distribution on $[0, 1]$ gives $1/m$ per row for
  any $m$.
- **It defines the focus scale.** Focus has no natural units. With uniform entry, $y$ is the
  *quantile of incident cases by focus*. For example, the top 20% of rows is exactly the 20% of new
  cases nearest the extrapulmonary end. As a loose check, extrapulmonary disease is very roughly
  15-20% of notified TB (notifications are not incidence).
- **The assumption has moved, not disappeared.** Any entry distribution could be made uniform by
  rescaling the focus axis. So "uniform entry plus straight-line drift" means "drift is linear in
  the quantile of focus at onset". We state that assumption openly rather than hiding it in an
  entry distribution.
- **Free entry weights would be poorly identified.** They would trade off against $v_\text{low}$
  and $v_\text{high}$: more people entering the healing rows looks much like those rows healing more.
  No data in the model currently inform the split.

## 9. Full specification

### 9.1 Rates on the grid

From cell $(i, j)$, with $v_x$ evaluated at the row's focus $y_i$ and $v_y$ at the column's extent
$x_j$:

| Move | Rate | Where |
|---|---|---|
| Right (more extent) | $D_x n^2 + v_x^+(y_i)\,n$ | Out of column $n$ it is TB death |
| Left (less extent) | $D_x n^2 + v_x^-(y_i)\,n$ | Not from column 1 |
| Heal | $\big(D_x + v_x^-(y_i)\big)\,n$ | Column 1 only; to the recovered stage |
| Down a row (towards the airways) | $D_y m^2 + c\,x_j\,m$ | Not from row $m$ |
| Up a row (away from the airways) | $D_y m^2$ | Not from row 1 |
| Entry | inflow $\times\ 1/m$ | Into each cell of column 1 |

Since $v_y = c\,x \ge 0$, only its positive part ever appears.

### 9.2 Parameters

The active stage has five parameters:

| Parameter | Units | Role | Mainly informed by |
|---|---|---|---|
| $v_\text{low}$ | axis/yr | Extent drift at the extrapulmonary end of the focus axis | Smear-negative cohorts |
| $v_\text{high}$ | axis/yr | Extent drift at the airway end of the focus axis | Smear-positive cohorts |
| $D_x$ | axis$^2$/yr | Waxing and waning of extent; sets the clock (section 10) | Timing in both cohort types |
| $D_y$ | axis$^2$/yr | Leakage between pathways | Weakly informed; likely to be prior-driven |
| $c$ | axis/yr | Pull towards the airways as extent grows; diagonal prevalence | Prevalence surveys cross-classified by severity and bacteriology (not yet collected) |

Entry, healing and death add no further parameters. For comparison, the current implementation has
six rates (progression and regression on each axis, self-recovery and TB death) plus the
hierarchical structure on the TB death rate.

## 10. How the landscape behaves

### 10.1 Fate and clock

Ignore movement between rows. The probability that someone entering a row eventually dies then
depends only on that row's **Peclet number**, $\text{Pe} = v_x/D_x$:

$$P(\text{death}) = \frac{1}{1 + e^{-\text{Pe}}}.$$

(The derivation is in the appendix.) Because the Scharfetter-Gummel scheme is exact for constant
drift, the grid gives this value at any $n$, not only in the limit. At $n = 96$:

| Pe | 10 | 3 | 2 | 0 | -1 |
|---|---|---|---|---|---|
| Formula | 1.000 | 0.953 | 0.881 | 0.500 | 0.269 |
| Grid | 1.000 | 0.953 | 0.881 | 0.500 | 0.269 |

(Under the earlier upwind scheme, with healing $(D + v^-)n$, the values were 0.909, 0.759, 0.698,
0.500 and 0.225: the extra healing lowered the fatality of every row with non-zero drift.)

At fixed Pe, changing $D_x$ only rescales time: doubling it halves every duration without changing
who dies. So:

- **Pe is a row's fate.** Large positive means near-certain death; large negative means
  near-certain healing.
- **$D_x$ is the clock.**
- **The row where $v_x = 0$ is a watershed.** Rows above it tend to heal and rows below it tend to
  die. It lies at $y^* = -v_\text{low}/(v_\text{high} - v_\text{low})$.

### 10.2 Illustrative 2-D results

These runs used the earlier upwind scheme, which heals more (section 5.2), so the P(death) values below are lower than the current scheme gives; they have not been re-run. They used an 18 x 18 grid, $v_\text{low} = -0.15$, $v_\text{high} = 0.45$ (watershed at
$y^* = 0.25$), $D_x = 0.05$, $D_y = 0.003$ and uniform entry. The values are illustrative, not
fitted. The outcomes below are for people entering at three points on the focus axis:

| Entry focus | Measure | Without the pull ($c = 0$) | With the pull ($c = 0.3$) |
|---|---|---|---|
| $y = 0.1$ | P(death) | 0.19 | 0.37 |
| $y = 0.5$ | P(death) | 0.73 | 0.80 |
| $y = 0.9$ | P(death) | 0.88 | 0.89 |
| $y = 0.1$ | Share of active time spent at $y > 2/3$ | 0.00 | 0.09 |

Steady-state prevalence by thirds of each axis (% of all active TB):

| Without the pull ($c = 0$) | Extent low | mid | high |
|---|---|---|---|
| Focus low (extrapulmonary) | 21.5 | 11.4 | 3.8 |
| mid | 17.4 | 14.0 | 7.1 |
| high (airway) | 9.5 | 9.2 | 6.1 |

| With the pull ($c = 0.3$) | Extent low | mid | high |
|---|---|---|---|
| Focus low (extrapulmonary) | 15.4 | 4.2 | 0.7 |
| mid | 19.0 | 12.0 | 4.3 |
| high (airway) | 13.8 | 17.0 | 13.6 |

The rows produce very different outcomes, from 19% to 88% dying. That is the kind of spread
needed for the smear-negative and smear-positive cohorts.

Without the pull, people stay on their pathways, but prevalence piles up in the slow rows at low
extent. The pull produces the diagonal pattern: severe extrapulmonary disease is rare but present
(0.7%), and severe airway disease is common (13.6%). Pathways still largely persist: extrapulmonary
entrants spent 9% of their time near the airway end. That leakage happens mainly among those whose
extent grows. The cost is a higher fatality in the top rows (37% against 19%), which a fit would
offset through $v_\text{low}$.

These P(death) values start from column 1. They cannot be compared directly with the cohort curves,
because the cohorts were recruited at diagnosis, further right on the grid (section 13).

### 10.3 The picture in words

People enter at the left edge and are carried by a current whose direction depends on their row.
In the extrapulmonary rows it runs left, back towards healing. In the airway rows it runs strongly
right, towards death. Once extent is substantial, a second, gentle current pulls people down
towards the airways. All the while, everyone is jostled at random: strongly left and right, so
disease waxes and wanes, and only weakly up and down, so pathways persist.

## 11. Grid resolution

The parameters mean the same thing at every $m$ and $n$, so the grid size should be chosen by
checking that results stop changing as it is refined. This gives:

- **The parameters keep their per-year units.** External evidence (durations, estimates of
  progression and regression) can be turned into priors once, rather than once per grid size.
- **The question "why this many compartments?" has an answer:** a convergence check, not a
  structural assumption.
- **Coarse development, fine reporting.** Develop and calibrate on a coarse grid, report on a finer
  one, and use the coarse posterior as a warm start.
- **Coordinate-based quantities carry over.** Screening sensitivity per cell (task B4) and
  infectiousness can be defined once as functions of $(x, y)$ and used at any resolution.

On a single row, the probability of dying is exact at any grid size and the mean duration is
stable even on coarse grids (section 5.4). The *timing* of events is less so. For example, with
$v = 0.3$ and $D = 0.03$, cumulative deaths at 2 years are 0.282, 0.204 and 0.218 at $n$ = 3, 12
and 96 (0.35, 0.26 and 0.22 under the upwind scheme). On the full grid, cumulative deaths from the
same starting point differ by up to 0.058 between 6 x 6 and 12 x 12 grids (0.046 under the upwind
scheme), roughly halving with each doubling. Two consequences:

- **There is a minimum useful grid.** Expect to need $n$ of roughly 12-24 for accurate timing.
- **A coarse-grid fit is a warm start, not an exact match.**

## 12. Identifiability and calibration

- **Sample $(\text{Pe}_\text{low}, \text{Pe}_\text{high}, D_x)$ rather than
  $(v_\text{low}, v_\text{high}, D_x)$.** It separates fate from clock, which should reduce
  correlation between parameters in the posterior.
- **The cohorts mainly identify fate and timing.** The proportion dying gives Pe at the relevant
  rows, and the shape of the curve over time gives $D_x$.
- **Prevalence surveys by category will mainly identify where people spend their time on the
  grid.** That informs $c$, and to some extent $D_y$.
- **Temperature matters most for case-finding.** If extent waxes and wanes a lot, many cases found
  by screening would have regressed anyway, and fewer deaths are prevented. Because healing is tied
  to $D_x$ (section 5.2), the cohort death proportions constrain the temperature through that
  assumption. If screening-round yields or data on movement between subclinical and clinical TB
  later disagree with the cohorts, the first relaxation is to free the healing rate, as
  $\kappa\,n$ with its own $\kappa$.
- **Parameters that can't be identified are acceptable.** $D_y$ and $c$ may end up prior-driven.
  What matters is that the fit to the data is good and the intervention effects are robust to them.

## 13. Open questions and next steps

1. **Cohort start positions.** *Decided:* the historical cohorts were prevalent cases of untreated
   TB, and we can't reconstruct how they were found, so each cohort starts from the steady-state
   prevalence that its own natural history produces, restricted to a band of focus. With constant
   entry into column 1, prevalence in each cell is proportional to the expected time an entrant
   spends there, $\tau = (-Q)^{-1} e$ ($Q$ the generator of the active cells, $e$ the entry
   distribution). It depends only on the landscape parameters, so it is recomputed for each
   parameter set rather than needing a population equilibrium first. Focus below $y = 0.2$ is
   extrapulmonary and dropped (the cohorts were pulmonary); open (smear-positive) cohorts start at
   $y \ge 0.6$, closed (smear-negative) ones at $0.2 \le y < 0.6$. Both thresholds are arbitrary.
   They imply that 56-66% of pulmonary prevalence is open (for $v_\text{high}$ from -0.2 to 0.4),
   against 47%, 48% and 68% in the three studies with both kinds of cohort (Baart De La Faille,
   Magnusson, Furth).
2. **Infectiousness.** The simplest form with no extra parameters is
   $\beta(x, y) = \beta_0\,x\,y$: infectiousness needs both load and airway access. Exponents
   ($x^a y^b$) can be added if the data require them.
3. **Observable categories.** Smear, culture or Xpert, CXR abnormality and symptoms, each as a
   function of $(x, y)$. Sputum tests probably depend on both coordinates, and CXR mainly on
   extent (tasks B1, B4).
4. **Where people go after healing:** to the recovered stage or back to the incipient stage
   (which may be restructured).
5. **Case detection and treatment** (task A6), as exits that depend on the cell.
6. **Possible extensions, only if the data require them:** an extent drift that changes along the
   row ($a_x$); a freely estimated healing rate ($\kappa$); a separate death rate out of column $n$.

### Implementation

The design is implemented in `src/tb_acf/tb_acf/active_course.py` and tested in
`tests/test_active_course.py`. `notebooks/01-ActiveLandscape.ipynb` shows equilibrium
distributions, `notebooks/03-CohortStage.ipynb` uses the landscape in the cohort model (the cohort
stage, `tb_acf.cohort_stage`) and `notebooks/04-SimStage.ipynb` in the population model (the sim
stage, `tb_acf.sim_stage`).

| Symbol | Parameter name |
|---|---|
| $v_\text{low}$ | `extent_drift_extrapul` |
| $v_\text{high}$ | `extent_drift_airway` |
| $D_x$ | `extent_diffusion` |
| $D_y$ | `focus_diffusion` |
| $c$ | `airway_pull` |

Flows are `extent_right`, `extent_left`, `focus_down` (towards the airways), `focus_up`, `healing`
and `tb_death`. Rates that vary by row (or by column) are set with one `Overwrite` per row (or per
column).

Helpers:

- `uniform_focus_split` gives the entry split across rows;
- `infectiousness_weights` gives the $x\,y$ weight at each cell centre;
- `point_start` puts a starting population at a point $(x_0, y_0)$, shared bilinearly between the
  nearest cell centres, so that it means the same at any grid size.
- `occupancy_start` gives a cohort's starting state: steady-state prevalence restricted to a focus
  band (`focus_band_weights`, which counts rows straddling a threshold in proportion), normalised
  to one person.

**Solver.** Rates grow with $n^2$ and $m^2$, so fine grids are stiff:

- On a 6 x 6 grid, summer4's default adaptive Tsit5 solver is accurate and fastest.
- From roughly 24 columns upwards it runs out of steps. Diffrax's implicit `Kvaerno5` (pass
  `solver=diffrax.Kvaerno5(), rtol=..., atol=...`) needs about 100 steps whatever the grid size.
- `solver="tsit5"` without tolerances means *fixed* steps of `dt`. That is unstable with these
  rates and should not be used.

**First calibration choices in `03-CohortStage.ipynb`:**

- The smear-positive cohorts start from open prevalence ($y \ge 0.6$), recomputed for each
  candidate $v_\text{high}$ (open question 1).
- $v_\text{high}$ varies between cohorts, normally distributed and integrated out on a grid. It
  takes over from the cohort-level TB death rate of the earlier model.
- $D_x = 0.13$ is fixed at the best value from a profile-likelihood check (unchanged by the new
  cohort start). Freeing it is possible, but costs about ten times more per likelihood
  evaluation, because the gradient then has to go through the ODE solves.
- $v_\text{low}$, $D_y$ and $c$ are fixed at illustrative values until the smear-negative cohorts
  and prevalence-survey data are added.

## 14. Decisions at a glance

| Decision | Reason | Rejected alternatives |
|---|---|---|
| Two coordinates: extent (load) and focus (airway proximity) | Separates load from access to the airways; pathways are rows | Focus as bacillary load |
| Continuous drift-diffusion landscape; grid is numerical only | Interpretable parameters; parameter count fixed; same model at any resolution | A free rate for each transition; a fixed number of compartments |
| Adjacent moves only | Simplicity and identifiability | Diagonal moves |
| Scharfetter-Gummel rates on the extent axis | Rates always valid; exact for constant drift; smooth in the drift (no kinks in the likelihood) | Splitting drift evenly (fails on coarse grids); upwind (extra spread, kinks where a row's drift crosses zero) |
| Entry into column 1; healing from column 1 at $D_x n\,B(v_x/D_x)$ | Clinical meaning of minimal pathology; doesn't depend on the grid; no parameter | Healing as the leftward move off the edge; a fixed rate; healing that fades with extent; a band defined as a fraction of the axis; a free healing parameter |
| Death as the rightward move out of column $n$ | No entry there; no parameter | A separate death rate |
| Focus edges are walls | Nobody leaves the active stage through focus | n/a |
| $v_x = v_\text{low}(1-y) + v_\text{high}\,y$ | Pathways with different fates; two fatality targets need two degrees of freedom | Fixing the intercept at zero; fixing the watershed position |
| $v_y = c\,x$ | Diagonal prevalence; pathways persist at entry | Uniform focus drift; drift depending on focus itself |
| Each drift depends only on the other coordinate | Parsimony: 3 drift parameters instead of 6 | Full planes |
| Constant $D_x \ne D_y$ | Fast waxing and waning against persistent pathways; avoids apparent drift from varying diffusion | Diffusion that varies with position; one shared temperature |
| Uniform entry across focus | No parameters; defines the focus scale; free weights would trade off against the drifts | A Beta or other entry distribution with free parameters |
| Cohorts start from steady-state prevalence in a focus band (open $y \ge 0.6$; closed $0.2 \le y < 0.6$) | Cohorts were prevalent untreated cases; detection back then is unknowable; no extra parameters | Starting at entry; a fixed point; modelling the detection process |
| No frailty (person-level aggressiveness) | Already more structure than published TB models; one parameter fits the cohort curve shapes | A fixed frailty stratum |

## References

- Erban R, Chapman SJ, Maini PK (2007). A practical guide to stochastic simulations of
  reaction-diffusion processes. arXiv:0704.1908. *An accessible introduction to diffusion as jumps
  between compartments at rate $D/h^2$.*
- Erban R, Chapman SJ (2007). Reactive boundary conditions for stochastic simulations of
  reaction-diffusion processes. *Physical Biology* 4:16. *Partially absorbing boundaries and why
  their rate scales with $1/h$.*
- Ratcliff R, McKoon G (2008). The diffusion decision model: theory and data for two-choice
  decision tasks. *Neural Computation* 20:873. Also Ratcliff R (1978), *Psychological Review*
  85:59. *Drift-diffusion between two absorbing boundaries, fitted to outcome proportions and
  timing; structurally the same as the healing-or-death problem.*
- Patankar SV (1980). *Numerical Heat Transfer and Fluid Flow*. *The upwind scheme and the Peclet
  number.*
- Scharfetter DL, Gummel HK (1969). Large-signal analysis of a silicon Read diode oscillator.
  *IEEE Transactions on Electron Devices* 16:64. *The exponentially fitted scheme that is exact
  for constant drift.*
- Hurtado PJ, Kirosingh AS (2019). Generalizations of the linear chain trick. *Journal of
  Mathematical Biology*. *Erlang chains: the zero-diffusion case of this scheme.*
- Coussens AK et al. The ICE framework for classifying TB states. *Source of the grid's layout.*

## Appendix: probability of death on a single row

Let $u(x)$ be the probability of eventually dying for someone at extent $x$, with constant drift
$v$ and diffusion $D$ (no movement between rows). It satisfies the backward equation

$$D\,u'' + v\,u' = 0,$$

with $u(1) = 1$ at the death edge. At the healing edge, the partially absorbing condition is
$D\,u'(0) = \kappa\,u(0)$, with $\kappa = D\,B(\text{Pe})$ and $\text{Pe} = v/D$; this is the
continuous form of the healing rate $D n\,B(v/D)$. The general solution is
$u(x) = A + C\,e^{-\text{Pe}\,x}$. The two conditions give

$$u(0) = \frac{v/\kappa}{1 + v/\kappa - e^{-\text{Pe}}},$$

and $v/\kappa = \text{Pe}/B(\text{Pe}) = e^{\text{Pe}} - 1$, so $u(0) = 1/(1 + e^{-\text{Pe}})$, the
formula in section 10.1. (With the upwind healing, $\kappa = D + v^-$, the same expression gives
$\text{Pe}/(\text{Pe} + 1 - e^{-\text{Pe}})$ for $\text{Pe} \ge 0$ and
$\text{Pe}/(1 - (1 - \text{Pe})e^{-\text{Pe}})$ for $\text{Pe} < 0$.)
