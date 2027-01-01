# Untreated active TB as a drift-diffusion landscape

**Status:** agreed design implemented in `src/tb_landscape/tb_landscape/active_course.py`
(see "Implementation" in Section 13). It answers tasks B2 and B3 (entry) in `TASKS.md` and part of B1.

This note describes how people move through the **active** stage of the model according to 
the natural history of undetected TB, from the moment they develop macroscopic pathology 
until they either recover or die. It records each choice we made and the reason for it, 
including the alternatives we tried and rejected.

---

## 1. Scope

In scope:

- movement within the active stage for untreated disease;
- how people enter the active stage (from the incipient stage) and leave it (healing or TB death).

Out of scope here (see Section 13):

- case detection, treatment and other health-system pathways;
- *Mtb* infection before macroscopic pathology, and progression from it (the infection and incipient
  compartments; "latency" in older literature and in parts of `tb_progression`);
- where the historical cohorts start on the grid;
- how grid cells map to things that can be observed (smear, culture, CXR, symptoms);
- the exact form of infectiousness.

## 2. Design principles

In order:

1. **Be true to the calibration data.** In particular, the model must reproduce two
distinct natural history trajectories that have been observed among cohorts of untreated TB 
(including in the data analysed by Ragonnet et al. in `data/`):

   | Cohorts | Number | Median cumulative TB deaths |
   |---|---|---|
   | O | 41 | 41% at 1 year, 55% at 5 years, 71% at 10 years |
   | C | 19 | 5% at 2 years, 14% at 5 years, 22% at 10 years |

   O and C are the two extremes of behaviour: those originally identified by Tiemersma et al. (2011) 
   have since been mapped to smear-positive and smear-negative disease, 
   and often referred to "open" and "closed" TB diagnoses in the original studies
   (`docs/cohort-stage.md`, Section 1).
   Here, it is not intended that these terms universally map to specific model states,
   although we use O and C as convenient symbols for the two ends of the focus axis introduced below.

   Later, we will also aim to reproduce prevalence surveys by disease category.
   This will require disease states to be distinguished according to 
   severity categories, such as pulmonary, smear-positive, etc.
   The mapping from disease states to these data sources will be achieved
   through an observation model overlaid upon the latent disease states.

   This is a central purpose of having two dimensions. Tests and symptoms (smear, culture, radiology,
   symptom screening) are treated as observations of a person's state, not as further states, so data
   on a new one call for a new observation model, not a new dimension. The landscape is
   fitted first to the hardest outcome, death, and is intended as a framework to which other data,
   from historical cohorts with bacteriological or radiological follow-up to ACF trials, can later be mapped.
2. **Parsimony.** Some individual parameters may not be identifiable.
   This is acceptable as long as the model is able to capture the calibration data,
   some parameter combinations are identifiable and the estimated effect of interventions 
   (especially active case-finding) is robust.
3. **Respect clinical understanding.** The approach should respect some limited but well-understood
   key aspects of the clinical understanding of TB, including:
   - disease can wax and wane;
   - disease can become more or less infectious or pulmonary-based;
   - severe forms of extrapulmonary disease are uncommon but may occur (e.g. miliary TB),
   while severe forms of pulmonary disease (e.g. cavitating) are more common.
4. **The number of compartments is not a epidemiological ingredient of the model.**
The design defines a continuous landscape. The number of compartments is only the chosen numerical resolution, 
which can be varied without changing what the parameters are intended to represent conceptually.

## 3. The two dimensions

Active TB is described by two coordinates, each scaled to $[0, 1]$:

- **Extent, $x$**: the amount, or load, of macroscopic pathology. $x = 0$ is no to minimal pathology and
  $x = 1$ is the most far-advanced disease.
- **Focus, $y$**: for pulmonary disease, its proximity to the airways. $y = 0$ is the C end
  (pulmonary disease furthest from the airways) and $y = 1$ the O end. Focus is
  deliberately *not* a measure of bacillary load - extent carries the load 
  and the parameters defining the transitions across extent and focus determine how
  these two characteristics interact.

**Extrapulmonary disease** is not on the focus axis; it is one extra row of its own (Section 3.1).

Because infectiousness needs both access to the airways and load, it depends on both
coordinates (Section 13).

### Layout and notation

The grid is **$m$ rows (focus) by $n$ columns (extent)**. This orientation follows the diagram of the ICE
framework (Coussens et al.), that is:

- non-infectious towards the top (the extrapulmonary row, then the C end of the pulmonary
  rows) and infectious (the O end of focus) towards at the bottom;
- because symptoms are expected to become more prominent with the extent of pathology, 
  subclinical (minimal extent) TB is placed towards the left and clinical (advanced extent) towards the right.

Stratifying by focus before extent in code is what produces this orientation. $m$ counts the pulmonary rows; the
extrapulmonary row is one additional row, such that there are $(m+1)\times n$ total TB states.

### 3.1 Extrapulmonary disease: its own row

In earlier stages of development, extrapulmonary disease was considered as the top band of the focus axis.
Two problems prompted us to change to representing it as its own row:

- **Its course came from extrapolation.** Extent drift is linear in focus, so the drift at the
  extrapulmonary end was the C cohorts' drift extended to $y = 0$. That extrapolated drift was
  strongly negative, so extrapulmonary disease healed within months.
  Under plausible parameter choices, it made up 20% of incidence
  but only about 2-4% of prevalence and about 1% of passive detections, whereas extrapulmonary TB
  is 15-20% of notifications in most settings.
  As such, no values of the pulmonary parameters are likely to give a realistic extrapulmonary share of both incidence and detections.
- **Position within the band meant nothing.** $y = 0.05$ and $y = 0.15$ were different states
  with no clinical difference between them, and how many there were depended on the grid.

Because of these considerations, the focus axis is now pulmonary only, 
and extrapulmonary disease is the first row (trait `extrapulmonary`) with:

- **its own extent drift and diffusion**, $v_E$ (`extent_drift_extrapulmonary`) and $D_E$
  (`extent_diffusion_extrapulmonary`); it heals out of column 1 and dies out of column $n$ like the
  other rows, so extent there reads as severity. With its own diffusion, its duration and fatality
  can be set apart from pulmonary disease using the same kinds of parameter (no separate death
  hazard): diffusion spreads people towards death, drift pulls them back towards healing;
- **its own share of incidence**, $p_E$ (`extrapulmonary_share`); the rest of entry is into the first
  pulmonary row, at the C end of the focus axis (Section 8);
- **extrapulmonary disease becoming pulmonary**, at a constant rate $k_E$
  (`extrapulmonary_to_pulmonary`, per year), into the first pulmonary row at the same extent. Nothing
  moves the other way. There is no separate state for combined pulmonary and extrapulmonary disease:
  anyone with pulmonary involvement is in a pulmonary row. Combined disease may be considered to
  comprise a greater proportion of the pulmonary disease closer to the C end of the focus spectrum,
  although this is not explicitly represented.

(An earlier version exchanged people both ways with the first pulmonary row by the focus diffusion
$D_y$, across a notional row width. The cohorts put $D_y$ near zero, about 0.0016 per year, so an
extrapulmonary entrant spent about 0.016 of its 0.57 years in pulmonary rows: the row was in effect
a separate model tied to a pulmonary parameter that had nothing to do with it.)

No cohort was extrapulmonary, and there are no cohort data on untreated extrapulmonary TB at all
(Ragonnet et al. 2021 found none). So $v_E$, $D_E$ and $k_E$ are fixed placeholders
(`tb_landscape.parameters`), solved together at the cohort stage's posterior medians (typical cohort,
6 x 6 grid) so that an extrapulmonary entrant has:

- a 20% chance of TB death, as for untreated smear-negative pulmonary TB (Tiemersma et al. 2011): a
  mix of nearly always fatal forms (meningitis, miliary) and rarely fatal ones (most pleural and
  lymph node disease);
- a 10% chance of becoming pulmonary while active (pulmonary TB after untreated pleurisy has
  resolved, 92 of 141 within about 5 years in Roper and Waring 1955, is relapse after recovery, not
  this transition);
- the same duration as pulmonary disease from entry (0.63 years against 0.60), so that with
  $p_E = 0.2$ extrapulmonary disease is 20% of prevalence.

That gives $v_E = -0.38$, $D_E = 0.30$ (about four times the pulmonary $D_x$: extrapulmonary courses
vary more) and $k_E = 0.16$ per year. They are to be revisited in the progression stage (the contact
cohorts include extrapulmonary cases) and the simulation stage (notifications by site). Its
infectiousness is zero, and passive detection treats it as $y = 0$.

```
                      extent x  ->   (columns j = 1 ... n)
                minimal / subclinical  --------->  far advanced / clinical
              +------+------+------+------+------+------+
  row 1   E   | <- ^ |      |      |      |      |  ->  | death
              +------+------+------+------+------+------+
 focus y  C   | <- ^ |      |      |      |      |  ->  | death
    |         +------+------+------+------+------+------+
    v         | <- ^ |      |      |      |      |  ->  | death
 (rows        +------+------+------+------+------+------+
  i = 1 ... m)| <- ^ |      |      |      |      |  ->  | death
  row m   O   +------+------+------+------+------+------+

   ^  = progression from infection (column 1 of the E row and of the first pulmonary row only)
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
| $B(z) = z/(e^z - 1)$, $B(0) = 1$ | Bernoulli function, used by the Scharfetter-Gummel algorithm for calculating transition rates; $B(-z) = B(z) + z$ |

## 4. The central idea: drift and diffusion

Each individual is considered to occupy a point $(x, y)$ that moves through the landscape under two influences:

- **Drift ($v$)**: a signed average speed, in complete disease axis-lengths per year.
  For example, a value of one would imply that people transition across the complete disease 
  spectrum over the course of one year on average.
- **Diffusion ($D$)**: random back-and-forth movement around that average, in axis-lengths
  squared per year. It is squared because diffusion spreads people by an amount that grows with
  the square root of time, not linearly with time itself (below and Section 4.3).
  It is the "temperature" of the system. By chance alone, a person wanders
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
  whatever $m$ and $n$ are, so the grid size is a choice of numerical resolution (Section 11).

### 4.1 Two layers: the continuous model and its compartmental approximation

The landscape exists in both conceptual and implementational forms.

1. **The target: a continuous drift-diffusion model.** People occupy points in the unit square and
   move as in the equation above. The density of people, $p(x, y, t)$, then follows an
   advection-diffusion (Fokker-Planck) equation,

   $$\frac{\partial p}{\partial t} = -\frac{\partial (v_x p)}{\partial x} - \frac{\partial (v_y p)}{\partial y}
   + D_x \frac{\partial^2 p}{\partial x^2} + D_y \frac{\partial^2 p}{\partial y^2},$$

   together with what happens at the two sides of the square (see Section 5).
   This is the model we intend to represent conceptually.
   Its parameters are the ones we interpret and put priors on, and it can be considered on its own
   terms, with no grid involved: the Peclet number (Section 4.2), the probability of death on a
   row (Section 10.1 and Appendix) and the watershed row come from this layer.
2. **The implementation: a compartmental model.** summer4 works with compartments and flows, so we
   cut the square into an $m \times n$ grid of cells and choose a rate for each move between
   neighbouring cells. People move only to an adjacent cell: left or right on extent, up or down
   on focus, never diagonally (diagonal movement arises from successive moves on the two axes). These rates approximate the continuous model; they are never identical to it.
   How close the approximation is depends on the grid size and on the formulae used for the rates
   (the *discretisation scheme*). Different schemes approximate the same continuous model with
   different errors.

Two consequences follow.

- **An implementation can be judged by convergence.** Results should stop changing as the grid is
  refined (Section 11). Where a grid result differs from the continuous one, the difference is
  approximation error, not a property of the disease.
- **The scheme is a numerical choice, not an epidemiological one.** We use the Scharfetter-Gummel
  scheme on both the extent and focus axes (Section 4.4) mainly for practical reasons to do with calibration:
  its rates are valid for any parameter values, and they change smoothly with the parameters, which NUTS needs.
  That it is also exact in some important respects (Section 4.4) is also an advantage.

A more epidemiologically familiar compartmental structure fits this framework. An Erlang (linear) chain of $n$ compartments, each left at rate $v n$, is the simplest scheme (upwind, Section 4.4) applied to drift with no diffusion.
The Erlang delay has mean $1/v$ and variance $1/(n v^2)$, and all of that variance comes from the discretisation: 
it shrinks towards zero as $n$ grows. In an Erlang chain $n$ is chosen to give the spread wanted. 
Here the spread is specified by $D$, and the
discretisation should add as little of its own as possible.

### 4.2 The Peclet number

Drift moves a person a distance proportional to time ($v t$), but diffusion spreads them by an
amount proportional only to the square root of time ($\sqrt{2 D t}$). So diffusion dominates over
short distances and drift over long ones. To compare them over a distance $L$, compare how long
each takes to cover it: about $L/|v|$ by drift and $L^2/D$ by diffusion. The ratio of the two
times, with the sign of the drift, is the **Peclet number**:

$$\text{Pe}(L) = \frac{v\,L}{D}.$$

- $|\text{Pe}(L)| \ll 1$: diffusion covers $L$ long before drift does, so movement over that distance
  looks like a random walk.
- $|\text{Pe}(L)| \gg 1$: drift gets there first, so movement looks like steady travel in one
  direction.
- The sign gives the direction of travel.

Another way to see this is that there is one distance over which drift and diffusion take equally
long. Setting $L/|v| = L^2/D$ gives the crossover distance $\ell = D/|v|$. Over distances
shorter than $\ell$ diffusion gets there first; over longer ones drift does. Pe is then simply
$L/\ell$, the number of crossover distances that fit into $L$ (with the sign of the drift).

Pe can only be calculated for a defined length $L$ and it can be assessed over any distance, 
even one that is larger than the axis considered. We use two lengths on the extent axis:

| Name | Length $L$ | Value | What it describes |
|---|---|---|---|
| Row Peclet number, $\text{Pe} = \text{Pe}(1)$ | The whole axis, 1 (from the healing edge to the death edge) | $v_x/D_x$ | The disease: a row's fate (Section 10.1) and its healing / progression to death rate (Section 5.2). Belongs to the continuous model and is independent of the grid. |
| Grid Peclet number, $\text{Pe}_n = \text{Pe}(1/n)$ | One cell, $1/n$ | $v_x/(D_x n) = \text{Pe}/n$ | The numerics: whether a scheme's rates are valid and how much spread it adds (Section 4.4). |

From here on, Pe with no argument or subscript always means the row Peclet number.

The row Peclet number belongs to the continuous model. The grid Peclet number is the continuous
model's parameters seen at the scale of one cell, so it is the single number that says how hard
the model is to represent on a given grid. Refining the grid pushes $\text{Pe}_n$ towards 0, and
every reasonable scheme converges, because at a small enough scale all movement looks diffusive.

For example, with $v_x = 0.1$ and $D_x = 0.05$: the row Pe is 2, so 88% of people entering the
row die (Section 10.1); the crossover distance is 0.5, half the axis; and at $n = 10$, $\text{Pe}_n
= 0.2$, so at the scale of one cell movement is mostly random.

### 4.3 Drift and diffusion as jumps between cells

As Section 4.1 set out, people on the grid move only to an adjacent cell. Each move has a rate
chosen so that the grid reproduces $v$ and $D$. Using extent ($n$ columns, width $h = 1/n$) as the example:

- **Drift alone is an Erlang chain.** If people move right at rate $v n$ from each of $n$
  compartments, the mean time to cross all of them is $n \times 1/(v n) = 1/v$, whatever $n$ is.
  So the drift part of a rate scales with $n$.
- **Diffusion adds equal jumps in both directions** at rate $D n^2$. Because the jumps are equal,
  they add spread but no net movement. They scale with $n^2$ because random steps partly cancel:
  wandering a given distance by chance takes about $(\text{number of cells})^2$ jumps.
  To see this, match the spread to the continuous model, in which the variance of position grows at
  $2D$ per year. (The 2 is just the convention by which $D$ is defined, from the diffusion equation
  $\partial p/\partial t = D\,\partial^2 p/\partial x^2$. Variance is the mean *squared*
  displacement, so every independent jump adds the same amount, whichever way it goes.) A jump at
  rate $r$ in each direction moves a person $\pm h$. Each jump adds $h^2$ to the variance, and
  jumps happen at total rate $2r$, so the variance grows at $2 r h^2$. Setting $2 r h^2 = 2D$ gives
  $r = D/h^2 = D n^2$. For example, with $D = 0.05$, the spread after one year should be
  $\sqrt{2 D} \approx 0.32$. At $n = 10$ there are 10 jumps a year of 0.1 each, and
  $\sqrt{10} \times 0.1 = 0.32$. At $n = 20$ there are 40 jumps of 0.05 each, and
  $\sqrt{40} \times 0.05 = 0.32$. Halving the cell width doubles the jumps needed for drift but
  quadruples those needed for diffusion.

### 4.4 Combining drift and diffusion: the discretisation scheme

With both drift and diffusion, every cell boundary has a rightward and a leftward flow, and the
drift has to be shared between them. Three constraints shape how.

- **The difference between the two rates must be $v n$.** That is what reproduces the drift.
- **The formula must work for either sign of $v$.** Extent drift changes sign across the rows (at
  the watershed, Section 10.1), and calibration explores parameter values in which any row's drift
  may be positive or negative. The same formula is used for every row, so it cannot assume a
  direction.
- **No rate may be negative.** In a compartmental model a flow is its rate times the stock of its
  *source* compartment. A negative rightward rate out of cell $j$ would move people from cell
  $j+1$ into cell $j$ in proportion to the number in cell $j$, not cell $j+1$, and could drive
  cell $j+1$ below zero. Movement against a direction has to be represented by a larger flow in
  the opposite direction, which is proportional to the right stock.

The schemes differ in what they do to the spread. With jumps of $h = 1/n$ at rates $r_R$ and
$r_L$, the variance grows at $(r_R + r_L)/n^2$ per year, so the grid behaves as if the diffusion
were $D_\text{eff} = (r_R + r_L)/(2n^2)$. The continuous model has $D_\text{eff} = D$. In terms of
the grid Peclet number:

| Scheme | Rate right | Rate left | Rates valid when | $D_\text{eff}/D$ |
|---|---|---|---|---|
| Even split | $D n^2 + v n/2$ | $D n^2 - v n/2$ | $\lvert\text{Pe}_n\rvert \le 2$ | 1 |
| Drift added to the rightward rate only | $D n^2 + v n$ | $D n^2$ | $\text{Pe}_n \ge -1$ | $1 + \text{Pe}_n/2$ |
| Upwind | $D n^2 + v^+ n$ | $D n^2 + v^- n$ | Always | $1 + \lvert\text{Pe}_n\rvert/2$ |
| Scharfetter-Gummel | $D n^2\,B(-\text{Pe}_n)$ | $D n^2\,B(\text{Pe}_n)$ | Always | $\tfrac{\text{Pe}_n}{2}\coth\tfrac{\text{Pe}_n}{2} \approx 1 + \text{Pe}_n^2/12$ |

- **Even split** has no extra spread, but a rate goes negative once drift is strong relative to
  diffusion at the cell scale, which happens on coarse grids.
- **Upwind** adds the drift only to the flow in the direction it points. The positive and negative
  parts, $v^+ = \max(v, 0)$ and $v^- = \max(-v, 0)$, are how one formula does this for either sign:
  exactly one of them is non-zero. When the sign of $v$ is known in advance, upwind is just the
  usual way of writing a flow in the direction it goes. Its rates are always valid, but it adds
  spread of $|v|/(2n)$, a fraction $|\text{Pe}_n|/2$ of $D$ (10% at $\text{Pe}_n = 0.2$). It
  also has a kink where $v$ crosses zero. With $v_x$ varying by row, the model's likelihood had a
  kink at every value of $v_O$ that put one row's drift at zero. Those gradient jumps
  made NUTS diverge.
- **Scharfetter-Gummel** (Scharfetter & Gummel 1969) uses the Bernoulli function
  $B(z) = z/(e^z - 1)$. Since $B(-z) = B(z) + z$, the difference between the rates is exactly
  $v n$. Both rates are positive for any $v$ and $D$, and smooth in $v$. With no drift both are
  $D n^2$; with strong drift the rate against it falls towards zero and the rate with it approaches
  $v n$. Their ratio is $e^{\text{Pe}_n}$, so $\text{Pe}_n$ is the log of how lopsided the two
  flows across each cell boundary are. The rates are the exact flux between two cells for constant
  drift and diffusion, which is why the probability of death on a row comes out exact at any $n$
  (Section 10.1). The timing of events is still only approximate on coarse grids (Section 11), and
  the extra spread, about $\text{Pe}_n^2/12$ of $D$ (0.3% at $\text{Pe}_n = 0.2$), is far
  smaller than upwind's.

Both axes use Scharfetter-Gummel. On the focus axis the drift $v_F\,x$ is never negative, so upwind
would have no kink there, and the focus moves first kept the upwind form ($D_y m^2 + v_F\,x\,m$
down, $D_y m^2$ up). But its extra spread, $v_F\,x/(2m)$, is not small next to a small $D_y$. With
$v_F = 0.3$ and $D_y = 0.003$ it is $0.025\,x$ at $m = 6$, several times $D_y$ in the right-hand
columns, so a coarse grid leaked between pathways much faster than $D_y$ alone implies. The focus
moves were switched to Scharfetter-Gummel for that reason, and for consistency with extent: down
$D_y m^2\,B(-\text{Pe}_y)$ and up $D_y m^2\,B(\text{Pe}_y)$, with $\text{Pe}_y = v_F\,x/(D_y m)$. The
switch raised steady-state prevalence in the 6 x 6 population model by 4% (458.9 against 439.6
per 100,000 at the test parameters), because fewer people leak out of the infectious rows.

As diffusion goes to zero, the Scharfetter-Gummel rates become the upwind rates with no diffusion
term: the rate with the drift tends to $v n$ and the rate against it to zero. The written form,
$D n^2 B(\mp\text{Pe}_n)$, divides by $D$, so the focus rates are computed in the equivalent form
$a\coth(a/b) \pm a$, with $a = v m/2$ and $b = D_y m^2$, which stays finite at $D_y = 0$ and gives
that limit exactly (`scharfetter_gummel_pair` in `active_course.py`).

## 5. Edges: entry, healing and death

| Edge | What happens | Rate out of the edge cell |
|---|---|---|
| Left edge of extent | Entry from the incipient stage is into column 1. Healing leaves from column 1. Nobody wanders through the edge. | Healing: $D_x n\,B(v_x/D_x)$ |
| Right edge of extent | Death. This is the ordinary rightward move continued off the grid. | Death: $D_x n^2\,B(-\text{Pe}_n)$ (same as the rightward rate) |
| Top and bottom edges of focus | Walls: nobody leaves the active stage through them. | None |

**Healing and death need no parameters of their own.** Both follow from the extent drift and
diffusion.

**The edges belong to the continuous model too.** Drift and diffusion say how people move inside
the square. They say nothing about what happens when someone reaches an edge, so a full
specification needs boundary conditions as well. From the perspective of the active TB submodel, the
death edge is *absorbing* (anyone reaching it leaves), the healing edge is *partially absorbing*
(people reaching it leave at a finite rate), the focus edges are *reflecting* (no flow through
them), and entry is a source at the healing edge. These are separate assumptions from the drift and
diffusion and do not conflict with them. But results depend on them: the probability of death on a
row (Section 10.1) comes from the drift, the diffusion *and* these two edges. The edges are also
what make the whole axis the natural length for the row Peclet number (Section 4.2): it is the
distance between healing and death. As with the moves between cells, putting the edges on the grid
is a further approximation, and Section 5.2 explains how the healing rate is chosen so that it does
not depend on $n$.

### 5.1 Why entry and healing are both in column 1

Clinically, active disease starts with no/minimal macroscopic pathology. Someone who becomes severely
ill and then recovers comes back down to minimal *active* pathology and leaves where they came
in. (Their scarring and residual damage are not considered active pathology.) So entry is into the lowest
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
and so does not add any further parameters. With no drift it is $D_x n$; with drift towards healing it approaches
$v_x^- n$; with drift away from healing it falls towards zero.

(Under the earlier upwind scheme the healing rate was $(D_x + v_x^-)\,n$, the leftward rate with
one power of $n$ removed from its diffusion part. It has a kink at $v_x = 0$ and heals more at
any non-zero drift: the two agree at $v_x = 0$, the gap grows to $D_x n$ in either tail, and at
$v_x/D_x = 0.6$ the upwind rate is 37% higher.)

The caveat is that healing is now tied to the same parameters as progression. Section 12 discusses
what that implies for identifiability.

### 5.3 Why death is the ordinary rightward move

Nobody enters at the right edge, so the problem of Section 5.2 does not arise there. Death is
simply continued progression off the grid. A separate death rate out of column $n$ (which would
also need to scale with $n$) would add a parameter that lets far-advanced disease linger before
or accelerate towards death. A single parameter already fits the shape of the cohort curves, 
so it is not included.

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

Two other options were previously considered and rejected:

- **A healing rate that fades with extent.** This doesn't depend on the grid, but it lets people
  heal from moderately extensive disease, which conflicts with Section 5.1.
- **Entry into and healing from a band defined as a fixed fraction of the axis** (for example, the
  lowest third). This doesn't depend on the grid either, but "the lowest state" should be the
  lowest column, not a proportion of the axis.

## 6. The drift landscape

### 6.1 Adopted form

$$v_x(y) = v_C\,(1 - y) + v_O\,y, \qquad v_y(x) = v_F\,x.$$

- **Extent drift varies by row but is constant along each row.** On the focus axis it is a
  straight line between $v_C$ at the C end ($y = 0$) and $v_O$ at the
  O end ($y = 1$); the extrapulmonary row has its own, $v_E$ (Section 3.1). Each row therefore has its own fate and speed, and this is what creates the "pathways" or "trajectories". The structures allows that $v_C$ may be negative,
  such that rows near the top tend to heal, and $v_O$ may be positive, such that rows near the bottom 
  are more likely to progress towards death.
- **Focus drift varies by column but is constant down a column.** We make the simplifying assumption that
  is zero at minimal extent and grows with extent: the more extensive the disease, 
  the stronger the pull towards the airways.
  This difference is what allows prevalence to concentrate down the diagonal of the grid.

$v_C$ and $v_O$ are deliberately named generically. They are the values of the
line at the ends of the axis, not the drift of a clinical group. The cohort stage estimates the line by
its values at $y = 0.25$ and $0.75$, the middles of the C and O halves (`docs/cohort-stage.md` section 5). A clinical category such as C
disease is a band of rows, and its average drift lies partway along the line.

### 6.2 Ensuring maximum parsimony

First, we assume that variation in drift is linear across axes and that 
each dimension's drift depends only on the other coordinate
(i.e. extent drift depends only on focus position and focus drift depends only on extent position).
Under these conditions, the most general linear version makes each drift a plane in both coordinates, 
which allows up to six parameters:

$$v_x = a_0 + a_y\,y + a_x\,x, \qquad v_y = b_0 + b_x\,x + b_y\,y.$$

We retain three of these parameters:

| Term | Effect | Decision | Reason |
|---|---|---|---|
| $a_0$, $a_y$ (equivalently $v_C$, $v_O$) | Rows differ in fate and speed | **Keep both** | The slope makes rows differ. The intercept sets the overall level, and so where the watershed between healing and dying rows falls (Section 10). With $a_0 = 0$, every row's drift is $\ge 0$ and its P(death) is $\ge 0.5$. That cannot reproduce the C cohorts (22% dead at 10 years). There are two separate fatality targets, so the line needs two degrees of freedom. |
| $b_x$ ($= v_F$) | Pull towards the airways grows with extent | **Keep** | Without it, prevalence piles up in the slow, healing rows at low extent rather than lying down the diagonal (Section 10). |
| $b_0$ | Pull towards the airways even at minimal extent | **Fix at 0** | Everyone enters in column 1, and pulmonary disease at the C end (Section 8). A non-zero $b_0$ would carry new entrants towards the airways before their disease had progressed at all, so disease that never extends would still reach rows with O-like fates, eroding the distinct C trajectory the cohorts require. With $b_0 = 0$, movement towards the airways happens only as extent grows. Fixing to zero also removes one parameter. |
| $a_x$ | Extent drift changes along a row (accelerating progression, or a "healing basin" at low extent with runaway disease beyond it) | **Drop for now. First candidate to add back.** | Biologically appealing, and possibly relevant to case-finding (finding cases while they are still in the basin). But one parameter already fits the shape of the cohort curves, so no current data call for it. |
| $b_y$ | Pull towards the airways grows with focus itself (disease near the C end moves towards the airways more slowly than disease further along the axis) | **Drop** | No firm clinical basis, and the requirements in Section 2 are met without it. |
### 6.3 Why not just slow focus diffusion?

Pulmonary disease starts at the C end (Section 8), so slow diffusion on focus alone would keep
almost everyone there. Reaching the O end takes focus drift, which grows with extent, so disease
reaches the airways as it extends, and the rows' different extent drifts ($v_C \ne v_O$) then give
the pathways different outcomes. Slow diffusion keeps the movement along focus mostly one-way.

## 7. Diffusion: extent by row, focus constant

Extent diffusion differs between O and C disease, and is constant along a row. Focus diffusion $D_y$ is one
constant. The extent diffusion of a pulmonary row at focus $y$ is a straight line on the log scale:

$$\log D_x(y) = (1 - w)\,\log D_C + w\,\log D_O, \qquad w = \frac{y - 0.25}{0.5}.$$

$D_C$ (`extent_diffusion_closed`) and $D_O$ (`extent_diffusion_open`) are the values at the middles of the C and O
halves, $y = 0.25$ and $0.75$. (Unlike $v_C$ and $v_O$, they are not the values at the ends of the axis.)
Elsewhere in this note $D_x$ means $D_x(y)$ of the row in question; with $D_C = D_O$ it is one constant,
as it was until 29 December 2026.

- **Why it varies with focus.** At a given Pe, $D_x$ sets the timing of a row's course and not its fate
  (Section 10.1). C cohorts rarely die, so their Pe is strongly negative. With one $D_x$, set mainly by the O
  cohorts' deaths, that needs a strong drift back to healing, and C disease is brief. The split lets
  C disease keep its own timing. How long it then lasts depends on the priors as well as the deaths
  (`docs/cohort-stage.md` section 8).
- **Why the log scale.** It keeps every row's diffusion positive. A straight line on the natural scale, through the
  same two points, is negative in the outermost C row of the 6 x 6 grid once $D_O > 4 D_C$.

- **Extent and focus differ:** extent waxes and wanes relatively quickly, while pathways persist. In the
  illustrative runs, $D_x = 0.05$ and $D_y = 0.003$ per year. With $D_y = 0.003$, a person wanders
  only about $\sqrt{2 \times 0.003 \times 3} \approx 0.13$ of the focus axis by chance over a
  3-year episode.
- **Constant along a row** (extent diffusion does not vary with extent):
  - The main clinical reason to vary it (more waxing and waning in minimal disease than in
    advanced cavitary disease) is already handled by drift. Spontaneous regression from advanced
    airway disease is rare because drift in those rows is strongly to the right.
  - Diffusion that varies along the axis it acts on has a technical cost. People accumulate where diffusion
    is low, which creates an apparent drift that wasn't specified through parameterisation,
    and the result depends on exactly how the diffusion term is discretised. Varying extent diffusion between
    rows avoids this, because it does not change along extent.
  - Diffusion is the least identified quantity in the model (Section 12). Letting it vary
    further would make that worse, and the split between $D_C$ and $D_O$ already does (`docs/cohort-stage.md` section 8).

A further simplification is possible if needed: $D_y = 0$. Rows would then change only through the
pull towards the airways, which grows with extent, and never back towards the extrapulmonary end.
This is kept in reserve in case $D_y$ is not identified. Setting $D_y = 0$ needs no change to
the model structure: the focus rates then take their zero-diffusion limit (Section 4.4), 
$v_F\,x\,m$ downwards and zero upwards.

## 8. Entry across focus, and where the cohorts start

### 8.1 Entry into the first pulmonary row

A share $p_E$ (`extrapulmonary_share`) of new cases enters the extrapulmonary row (Section 3.1). The
rest enter column 1 of the first pulmonary row, at the C end of the focus axis. This adds no
parameters.

- **It mirrors entry on extent.** New disease is minimal (column 1) and furthest from the airways.
  Focus drift ($v_F x$, Section 6) then carries disease towards the airways as it extends, so the
  O end is reached only by disease that has extended.
- **It does not depend on the grid.** All pulmonary entry is at $y \in [0, 1/m]$, which tends to
  the point $y = 0$ as $m$ grows.
- **It fits the O shares; uniform entry did not.** With entry spread evenly over the pulmonary
  rows (the earlier design), prevalence piled up where extent drift crosses zero, which lay above
  the O/C threshold. In pooled fits (every cohort at the same drifts, fitted to the deaths and the
  O shares of the studies with both kinds of cohort; made while the threshold was 0.7 and with
  Baart De La Faille's cohorts as Ragonnet et al. used them) the modelled O share of pulmonary
  patients was 0.8-0.97 against 0.56 in the data. Entering at the C end, the fitted O share was
  0.53, and the log-likelihood was higher by about 14 (cohorts starting as patients at diagnosis
  in both), with no extra parameter.
- **Focus has no natural units.** With entry at a point, the scale of the focus axis is set by
  focus drift and by where O begins (the O/C threshold, `OPEN_FOCUS_MIN`, `docs/cohort-stage.md`).
  The threshold is a convention: at another, the drifts rescale.

### 8.2 Where the historical cohorts start: patients at diagnosis

The historical cohorts were people with untreated TB, recruited at diagnosis, so each cohort starts
from where people are on the landscape when they are diagnosed (`diagnosed_start`), restricted to
its type's band of focus. Diagnosis is a hazard $r\,x$ in each cell: zero at minimal extent and
$r$ (`diagnosis_rate`, per year) at full extent, which also stands for the symptoms and smear
positivity that grow with extent and lead to diagnosis. With constant entry $e$ into column 1, the
expected time an entrant spends undiagnosed in each active cell is

$$\tau = \big(-(Q - \mathrm{diag}(r\,w))\big)^{-1} e, \qquad w_{ij} = x_j,$$

with $Q$ the generator of the active cells (moves, healing, TB death and background death). The
flux of diagnoses out of each cell is $r\,w\,\tau$, and its distribution is the cohort's starting
state. It depends only on the landscape parameters, so it is recomputed for each parameter set.

- **$r = 0$ (no depletion)** is the limit of rare diagnosis: $\tau$ is then the steady-state
  prevalence of untreated TB, and patients are diagnosed in proportion to prevalence times extent.
  It is not "no diagnosis": diagnosis is too rare to change the course of the undiagnosed.
- **$r > 0$** depletes the undiagnosed population: people are diagnosed before their disease
  reaches greater extent, and more so in the faster (O) rows, so the patients at diagnosis are less
  extensive and fewer of them are O.
- **Two main analyses.** $r$ is fixed at 0, and estimated (flat prior on $[0, 2]$ per year, shared
  by every cohort). In the pooled fits of Section 8.1 the estimate went to its lower bound, and
  fixing $r$ at 0.5, 1 or 2 lowered the log-likelihood by 8, 14 and 22 (at 1 and 2 by giving up
  on the O shares). $r = 0$ is carried forward for parsimony (`docs/cohort-stage.md`).
- **Diagnosis is only in the start.** It is not a flow of the cohort model: once diagnosed, the
  cohorts were followed untreated.

## 9. Full specification

### 9.1 Rates on the grid

From cell $(i, j)$, with $v_x$ and $D_x$ evaluated at the row's focus $y_i$ and $v_y$ at the column's extent
$x_j$:

| Move | Rate | Where |
|---|---|---|
| Right (more extent) | $D_x n^2\,B\big(-v_x(y_i)/(D_x n)\big)$ | Out of column $n$ it is TB death |
| Left (less extent) | $D_x n^2\,B\big(v_x(y_i)/(D_x n)\big)$ | Not from column 1 |
| Heal | $D_x n\,B\big(v_x(y_i)/D_x\big)$ | Column 1 only; to the recovered stage |
| Down a row (towards the airways) | $D_y m^2\,B\big(-v_y(x_j)/(D_y m)\big)$ | Pulmonary rows; not from row $m$ |
| Up a row (away from the airways) | $D_y m^2\,B\big(v_y(x_j)/(D_y m)\big)$ | Pulmonary rows; not from row 1 |
| Extrapulmonary to pulmonary row 1 | $k_E$ | Same column; nothing moves the other way |
| Entry | inflow $\times\, p_E$; inflow $\times\, (1 - p_E)$ | Extrapulmonary row; first pulmonary row; column 1 |

Here $v_y(x_j) = v_F\,x_j$, which is never negative. In the extrapulmonary row, $v_x = v_E$ and $D_E$ replaces $D_x$.

### 9.2 Parameters

The active stage has ten parameters:

| Parameter | Units | Role | Mainly informed by |
|---|---|---|---|
| $v_C$ | axis/yr | Net rate of transition towards increased severity (i.e. extent drift) at the C end of the pulmonary focus axis) | C cohorts |
| $v_O$ | axis/yr | Net rate of transition towards increased severity (i.e. extent drift) at the O end of the pulmonary focus axis | O cohorts |
| $D_C$ | axis $^2$/yr | Fluctuation in extent at the middle of the C half (y = 0.25); sets the temperature of the extent axis (Section 10) there | Timing in C cohorts, weakly |
| $D_O$ | axis $^2$/yr | The same at the middle of the O half (y = 0.75) | Timing in O cohorts |
| $D_y$ | axis $^2$/yr | Leakage between pathways | Only informed by higher values being downweighted to keep pathways separate |
| $v_F$ | axis/yr | Focus drift (towards the airways) at maximal extent, $x = 1$; it falls linearly to zero at minimal extent. Produces diagonal prevalence | Prevalence surveys cross-classified by severity and bacteriology |
| $v_E$ | axis/yr | Extent drift in the extrapulmonary row only | Fixed (Section 3.1); later stages |
| $D_E$ | axis $^2$/yr | Extent diffusion in the extrapulmonary row only | Fixed (Section 3.1); later stages |
| $k_E$ | /yr | Extrapulmonary disease becoming pulmonary | Fixed (Section 3.1); later stages |
| $p_E$ | proportion | Share of incidence that is extrapulmonary | Fixed |

Entry, healing and death add no further parameters. For comparison, the compartmental structure
this landscape replaced (this project's earlier model) had six rates (progression and regression
on each axis, self-recovery and TB death) plus the hierarchical structure on the TB death rate.

## 10. How the landscape behaves

*The results in this section were computed before extrapulmonary disease became its own row
(Section 3.1), on a focus axis whose top rows were extrapulmonary; "extrapulmonary" rows below
are those top rows. They also used uniform entry over focus, before entry moved to the first
pulmonary row (Section 8). The behaviour they show (fate and clock by row) is that of the pulmonary
landscape; the prevalence tables are not.*

### 10.1 Fate and clock

Ignore movement between rows. The probability that someone entering a row eventually dies then
depends only on that row's **Peclet number**, $\text{Pe} = v_x/D_x$:

$$P(\text{death}) = \frac{1}{1 + e^{-\text{Pe}}}.$$

(The derivation is in the Appendix.) Because the Scharfetter-Gummel scheme is exact for constant
drift, the grid gives this value at any $n$, not only in the limit. At $n = 96$:

| Pe | 10 | 3 | 2 | 0 | -1 |
|---|---|---|---|---|---|
| Formula | 1.000 | 0.953 | 0.881 | 0.500 | 0.269 |
| Grid | 1.000 | 0.953 | 0.881 | 0.500 | 0.269 |

(Under the earlier upwind scheme, with healing $(D + v^-)n$, the values were 0.909, 0.759, 0.698,
0.500 and 0.225: the extra healing lowered the fatality of every row with non-zero drift.)

At fixed Pe, changing $D_x$ only rescales time: doubling it halves every duration without changing
who dies. So:

- **Pe is a row's fate.** Increasing positive numbers mean increasing probability of death;
  increasing negative numbers mean increasing probability of healing.
- **The row where $v_x = 0$ is the watershed point.** Rows above it tend to heal and rows below it tend to
  die. It lies at $y^* = -v_C/(v_O - v_C)$.

### 10.2 Illustrative 2-D results

These runs used the earlier upwind scheme, which heals more (Section 5.2), so the P(death) values below are lower than the current scheme gives; they have not been re-run. They used an 18 x 18 grid, $v_C = -0.15$, $v_O = 0.45$ (watershed at
$y^* = 0.25$), $D_x = 0.05$, $D_y = 0.003$ and uniform entry. The values are illustrative, not
fitted. The outcomes below are for people entering at three points on the focus axis:

| Entry focus | Measure | Without the pull ($v_F = 0$) | With the pull ($v_F = 0.3$) |
|---|---|---|---|
| $y = 0.1$ | P(death) | 0.19 | 0.37 |
| $y = 0.5$ | P(death) | 0.73 | 0.80 |
| $y = 0.9$ | P(death) | 0.88 | 0.89 |
| $y = 0.1$ | Share of active time spent at $y > 2/3$ | 0.00 | 0.09 |

Steady-state prevalence by thirds of each axis (% of all active TB):

| Without the pull ($v_F = 0$) | Extent low | mid | high |
|---|---|---|---|
| Focus low (extrapulmonary) | 21.5 | 11.4 | 3.8 |
| mid | 17.4 | 14.0 | 7.1 |
| high (airway) | 9.5 | 9.2 | 6.1 |

| With the pull ($v_F = 0.3$) | Extent low | mid | high |
|---|---|---|---|
| Focus low (extrapulmonary) | 15.4 | 4.2 | 0.7 |
| mid | 19.0 | 12.0 | 4.3 |
| high (airway) | 13.8 | 17.0 | 13.6 |

The rows produce very different outcomes, from 19% to 88% dying. That is the kind of spread
needed for the C and O cohorts.

Without the pull, people stay on their pathways, but prevalence piles up in the slow rows at low
extent. The pull produces the diagonal pattern: severe disease in the top (then extrapulmonary)
rows is rare but present (0.7% of all active TB at steady state), and severe airway disease is
common (13.6%).
Pathways still largely persist: extrapulmonary
entrants spent 9% of their time near the O end. That leakage happens mainly among those whose
extent grows. The cost is a higher fatality in the top rows (37% against 19%), which a fit would
offset through $v_C$.

These P(death) values consider incident cases (entries into Column 1). 
They cannot be compared directly with the cohort curves,
because the cohorts were recruited at diagnosis, further right on the grid (Section 13).

### 10.3 The picture in words

People enter at the upper-left corner from which they spread out and are carried by a current whose direction depends on their row.
In the extrapulmonary rows it runs left, back towards healing. In the airway rows it runs strongly
right, towards death. If extent is substantial, another, gentle current pulls people down
towards the airways. All the while, everyone is jostled at random: more strongly left and right, so
disease waxes and wanes, and only weakly up and down, so pathways persist.

## 11. Grid resolution

The parameters mean the same thing at every $m$ and $n$, so the grid size should ideally be chosen by
checking that results stop changing as it is extended. This gives:

- **The parameters keep their per-year units.** External evidence (durations, estimates of
  progression and regression) can be turned into priors once, rather than once per grid size.
- **The question "why this many compartments?" has an answer:** a convergence check, not a
  structural assumption.
- **Coarse development, fine reporting.** Develop and calibrate on a coarse grid, report on a finer
  one, and use the coarse posterior as a warm start.
- **Coordinate-based quantities carry over.** Screening sensitivity per cell (task B4) and
  infectiousness can be defined once as functions of $(x, y)$ and used at any resolution.

On a single row, the probability of dying is exact at any grid size and the mean duration is
stable even on coarse grids (Section 5.4). The *timing* of events is less so. For example, with
$v = 0.3$ and $D = 0.03$, cumulative deaths at 2 years are 0.282, 0.204 and 0.218 at $n$ = 3, 12
and 96 (0.35, 0.26 and 0.22 under the upwind scheme). On the full grid, cumulative deaths from the
same starting point differ by up to 0.058 between 6 x 6 and 12 x 12 grids (0.046 under the upwind
scheme), roughly halving with each doubling. Two consequences:

With entry into the first pulmonary row (Section 8.1), which covers $y \in [0, 1/m]$, the focus
grid matters more: at the illustrative values of Section 10.2, P(death) of an entrant is 0.60, 0.43
and 0.35 on 3 x 3, 6 x 6 and 12 x 12 grids (`01-ActiveLandscape.ipynb`), because on a coarse grid
entrants start further along the focus axis. Fitted parameters absorb some of this: the cohort
stage's pooled fits on 6 x 6 and 8 x 8 grids gave similar drifts and fits.

- **There is a minimum useful grid.** Expect to need $n$ of roughly 12-24 for accurate timing at given
  parameters. Fitted on a coarse grid, the parameters absorb much of the error: the cohort stage is also
  fitted on 2 x 2 and 4 x 4 grids, for simpler models (`docs/cohort-stage.md` section 11).
- **A coarse-grid fit is a warm start, not an exact match.**

## 12. Identifiability and calibration

- **Sample Pe and diffusion rather than drift and diffusion.** It separates fate from clock, and a flat prior on
  Pe does not favour large diffusions as one on the drift does. The cohort stage does this at the middles of
  the C and O halves (`docs/cohort-stage.md` sections 5 and 8).
- **The cohorts mainly identify fate and timing.** The proportion dying gives Pe at the relevant
  rows, and the shape of the curve over time gives $D_x$.
- **People whose bacteriology was repeated inform movement along focus** ($D_y$, $v_F$) and how long C disease lasts ($D_C$). The
  cohort stage uses one study of conversion from C to O and one of reversion (`docs/cohort-stage.md` section 6). Without them
  the deaths allow two solutions: a strong pull $v_F$ with little $D_y$, or almost no pull with a larger $D_y$ (section 8 there).
- **Prevalence surveys by category will mainly identify where people spend their time on the
  grid.** That informs $v_F$, and to some extent $D_y$.
- **Temperature matters most for case-finding.** If extent waxes and wanes a lot, many cases found
  by screening would have regressed anyway, and fewer deaths are prevented. Because healing is tied
  to $D_x$ (Section 5.2), the cohort death proportions constrain the temperature through that
  assumption. If screening-round yields or data on movement between subclinical and clinical TB
  later disagree with the cohorts, the first relaxation is to free the healing rate, as
  $\kappa\,n$ with its own $\kappa$.
- **Parameters that can't be identified are acceptable.** $D_y$ and $v_F$ may end up prior-driven.
  This is acceptable if the chosen priors reflect our true uncertainty around these quantities.
  What matters is that the fit to the data is good and the intervention effects are robust to them.

## 13. Open questions and next steps

1. **Cohort start positions.** *Decided:* each cohort starts as patients at diagnosis
   (Section 8.2), restricted to a band of focus: the cohorts were pulmonary, so the extrapulmonary
   row is dropped; O cohorts start at $y \ge y_O$ (`OPEN_FOCUS_MIN`, 0.5) on the pulmonary axis,
   C cohorts below it. The O share of pulmonary patients at diagnosis is fitted to the studies that
   report both kinds of cohort (Furth and Magnusson; `docs/cohort-stage.md`).
2. **Infectiousness.** The simplest form with no extra parameters is
   $\beta(x, y) = \beta_\text{max}\,x\,y$, where $\beta_\text{max}$ is the infectiousness of
   far-advanced disease at the O end ($x = y = 1$), the most infectious point on the grid:
   infectiousness needs both load and airway access. Exponents ($x^a y^b$) can be added if the
   data require them.
3. **Observable categories.** Smear, culture or Xpert, CXR abnormality and symptoms, each as a
   function of $(x, y)$. Sputum tests probably depend on both coordinates, and CXR mainly on
   extent (tasks B1, B4).
4. **Where people go after healing:** to the recovered stage or back to the incipient stage
   (which may be restructured).
5. **Case detection and treatment** (task A6), as exits that depend on the cell. *Detection
   designed* in `tb_progression`'s `docs/case-detection.md`; treatment still open.
6. **Possible extensions, only if the data require them:** an extent drift that changes along the
   row ($a_x$); a freely estimated healing rate ($\kappa$); a separate death rate out of column $n$.

### Implementation

The design is implemented in `src/tb_landscape/tb_landscape/active_course.py` and tested in
`tests/test_active_course.py`. `notebooks/01-ActiveLandscape.ipynb` shows equilibrium
distributions, `notebooks/03-CohortStage.ipynb` uses the landscape in the cohort model (the cohort
stage, `tb_landscape.cohort_stage`), and the progression stage builds on it ([tb_progression](https://github.com/monash-emu/tb_progression)).
The population model that used it (the simulation stage) is at the tag
`simulation-stage`.

| Symbol | Parameter name |
|---|---|
| $v_C$ | `extent_drift_closed` |
| $v_O$ | `extent_drift_open` |
| $D_C$ | `extent_diffusion_closed` |
| $D_O$ | `extent_diffusion_open` |
| $D_y$ | `focus_diffusion` |
| $v_F$ | `focus_drift` |
| $v_E$ | `extent_drift_extrapulmonary` |
| $D_E$ | `extent_diffusion_extrapulmonary` |
| $k_E$ | `extrapulmonary_to_pulmonary` |
| $p_E$ | `extrapulmonary_share` |

Flows are `extent_right`, `extent_left`, `focus_down` (towards the airways), `focus_up`,
`extrapulmonary_to_pulmonary` (from the extrapulmonary row into the first pulmonary row),
`healing` and `tb_death`. Rates that vary by row (or by column) are set with one `Overwrite` per row (or per
column).

Helpers:

- `entry_focus_split` gives the entry split across rows (`extrapulmonary_share` to the
  extrapulmonary row, the rest to the first pulmonary row);
- `infectiousness_weights` gives the $x\,y$ weight at each cell centre (zero in the extrapulmonary row);
- `point_start` puts a starting population at a point $(x_0, y_0)$, shared bilinearly between the
  nearest cell centres, so that it means the same at any grid size.
- `diagnosed_start` gives a cohort's starting state: patients at diagnosis
  (`diagnosed_distribution`, Section 8.2) restricted to a focus band (`focus_band_weights`, which
  counts rows straddling a threshold in proportion), normalised to one person;
  `steady_state_prevalence` is the prevalence of untreated TB.

**Solver.** Rates grow with $n^2$ and $m^2$, so fine grids are stiff:

- On a 6 x 6 grid, summer4's default adaptive Tsit5 solver is accurate and fastest.
- From roughly 24 columns upwards it runs out of steps. Diffrax's implicit `Kvaerno5` (pass
  `solver=diffrax.Kvaerno5(), rtol=..., atol=...`) needs about 100 steps whatever the grid size.
- `solver="tsit5"` without tolerances means *fixed* steps of `dt`. That is unstable with these
  rates and should not be used.

**Calibration choices in `03-CohortStage.ipynb`:**

- Every cohort starts as patients at diagnosis in its type's band of the pulmonary focus
  axis: at or above $y_O$ (`OPEN_FOCUS_MIN`) for O cohorts, below it for C cohorts, recomputed for
  each cohort's own natural history (Section 8.2).
- The six pulmonary landscape parameters are estimated; the extrapulmonary row's four are fixed
  (Section 3.1). Each cohort has its own $v_O$ and
  $v_C$, set by its Pe at the middles of the C and O halves; one standardised cohort effect moves the Pe of the cohort's
  own half, with one between-cohort SD for both (`docs/cohort-stage.md` section 5); $D_C$, $D_O$, $D_y$ and $v_F$ are shared by all cohorts. NUTS samples the cohort effects
  directly (non-centred). $v_O$ takes over from the cohort-level TB death rate of the
  earlier model; $v_C$ is what lets the C cohorts die more slowly than the O ones
  under one natural history.
- Each cohort's curve is the exact solution of the linear cohort model, a matrix exponential
  ($y(t + \Delta t) = e^{Q \Delta t} y(t)$), whose gradient compiles in seconds.
- $D_C$ and $D_O$ each have a lognormal prior (median 0.05 per year): on a 6 x 6 grid, values below about 0.01
  barely change the curves, because the grid's own numerical diffusion swamps them (Section 7).
- With entry at the C end, the O end is reached only through $v_F$, so the O shares of the
  studies with both kinds of cohort inform it.
- The posterior means are the simulation stage's fixed values for now (`tb_landscape.parameters`).

## 14. Decisions at a glance

| Decision | Reason | Rejected alternatives |
|---|---|---|
| Two coordinates: extent (load) and focus (airway proximity) | Separates load from access to the airways; pathways are rows | Focus as bacillary load |
| Continuous drift-diffusion landscape; grid is numerical only | Interpretable parameters; parameter count fixed; same model at any resolution | A free rate for each transition; a fixed number of compartments |
| Adjacent moves only | Simplicity and identifiability | Diagonal moves |
| Scharfetter-Gummel rates on both axes | Rates always valid; exact for constant drift; smooth in the drift (no kinks in the likelihood); little extra spread, which matters most on focus, where $D_y$ is small | Splitting drift evenly (fails on coarse grids); upwind (extra spread, which swamped $D_y$ on coarse grids; kinks where a row's drift crosses zero) |
| Entry into column 1; healing from column 1 at $D_x n\,B(v_x/D_x)$ | Clinical meaning of minimal pathology; doesn't depend on the grid; no parameter | Healing as the leftward move off the edge; a fixed rate; healing that fades with extent; a band defined as a fraction of the axis; a free healing parameter |
| Death as the rightward move out of column $n$ | No entry there; no parameter | A separate death rate |
| Focus edges are walls | Nobody leaves the active stage through focus (the extrapulmonary row is reached only at entry) | n/a |
| $v_x = v_C(1-y) + v_O\,y$ | Pathways with different fates; two fatality targets need two degrees of freedom | Fixing the intercept at zero; fixing the watershed position |
| $v_y = v_F\,x$ | Diagonal prevalence; pathways persist at entry | Uniform focus drift; drift depending on focus itself |
| Extrapulmonary disease as one row of its own, with its own extent drift, extent diffusion and share of incidence, becoming pulmonary at a constant rate (Section 3.1) | The linear drift extrapolated from C cohorts made it heal within months (about 1% of detections); position within an extrapulmonary band meant nothing | A band of the focus axis; a separate compartment outside the landscape; a target on its prevalence |
| Each drift depends only on the other coordinate | Parsimony: 3 drift parameters instead of 6 | Full planes |
| $D_x \ne D_y$; $D_x$ constant along a row, log-linear between $D_C$ and $D_O$ across rows (Section 7) | Fast waxing and waning against persistent pathways; lets C disease last without raising its mortality; avoids apparent drift | One $D_x$ for every row (until 29 December 2026: tied the timing of C disease to that of O); diffusion that varies along extent; one shared temperature |
| Pulmonary entry into the first row, at the C end (Section 8.1) | Mirrors entry at minimal extent; no parameters; uniform entry put the O share at 0.8-0.97 against 0.56 observed | Uniform entry across focus; a Beta or other entry distribution with free parameters |
| Cohorts start as patients at diagnosis, hazard $r\,x$, in a focus band (O: $y \ge y_O$; C: below it) (Section 8.2) | Cohorts were recruited at diagnosis, more likely the more extensive the disease; one parameter, $r$, fixed at 0 and estimated in the two main analyses | Steady-state prevalence (no weight on extent); starting at entry; a fixed point |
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
formula in Section 10.1. (With the upwind healing, $\kappa = D + v^-$, the same expression gives
$\text{Pe}/(\text{Pe} + 1 - e^{-\text{Pe}})$ for $\text{Pe} \ge 0$ and
$\text{Pe}/(1 - (1 - \text{Pe})e^{-\text{Pe}})$ for $\text{Pe} < 0$.)
