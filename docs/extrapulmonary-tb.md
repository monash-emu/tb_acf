# Extrapulmonary TB

An optional addition to the landscape of pulmonary TB ([`active-tb-landscape.md`](active-tb-landscape.md)), for models that
need extrapulmonary disease. The landscape stage concerns pulmonary TB. No cohort was extrapulmonary, and there are no
cohort data on untreated extrapulmonary TB (Ragonnet et al. 2021), so none of the parameters below is estimated in this
project.

## Structure

Extrapulmonary disease has an extent axis but no position on the focus axis, which describes the proximity of pulmonary
disease to the airways. For extrapulmonary disease, extent represents severity. It has:

- **its own extent drift and diffusion**, $v_E$ and $D_E$. People recover and die at the two ends of extent, as with
  pulmonary disease. Separate values allow the duration and fatality of extrapulmonary disease to differ from those of
  pulmonary disease, without a separate death rate;
- **its own share of new active TB**, $p_E$, which starts at minimal extent. The remainder starts as pulmonary disease at
  the C end of focus;
- **a constant rate of becoming pulmonary**, $k_E$, into the C end of focus at the same extent. There is no movement in the
  other direction.

Anyone with pulmonary involvement is classed as having pulmonary disease, so combined disease has no state of its own. It
could be considered to make up more of the disease near the C end of focus than near the O end, but this is not represented
explicitly.

Extrapulmonary disease was first represented as one end of the focus axis. This was abandoned because its course was then
extrapolated from that of C disease, and because positions within that part of the axis had no clinical meaning. Movement
into pulmonary disease through the focus diffusion $D_y$ was also abandoned, because that parameter describes pulmonary
disease. These and other alternatives are in [`alternative-approaches.md`](alternative-approaches.md).

## Parameters

| Symbol | Name in code | Meaning | Units |
|---|---|---|---|
| $v_E$ | `extent_drift_extrapulmonary` | Extent drift | axis/year |
| $D_E$ | `extent_diffusion_extrapulmonary` | Extent diffusion | axis²/year |
| $k_E$ | `extrapulmonary_to_pulmonary` | Rate of becoming pulmonary | /year |
| $p_E$ | `extrapulmonary_share` | Share of new active TB | proportion |

The values, which are placeholders, and their sources are in `tb_landscape.parameters`. $v_E$, $D_E$ and $k_E$ were solved
together so that new extrapulmonary disease has:

- **a risk of death from TB equal to that of untreated smear-negative pulmonary TB** (Tiemersma et al. 2011). This stands
  for a mixture of forms that are nearly always fatal (meningitis and miliary TB) and forms that rarely are (most pleural
  and lymph node disease);
- **a small chance of becoming pulmonary while active.** Pulmonary TB after untreated pleurisy has resolved (Roper and
  Waring 1955) is relapse after recovery, which is a different process;
- **about the same duration as pulmonary disease**, so that its share of prevalence is the same as its share of new disease.

These depend on the pulmonary parameters and on the grid, so the values need to be solved again if either changes.

## Implementation

On the grid, extrapulmonary disease is one additional row (trait `extrapulmonary` of the `focus` property), placed before the
$m$ pulmonary rows, giving $(m + 1) \times n$ compartments. The extent, recovery and death rates are those of
`active-tb-landscape.md` ("Rates from each cell"), with $v_E$ and $D_E$ in place of $v_x$ and $D_x$. The flow
`extrapulmonary_to_pulmonary` moves people to the first pulmonary row in the same column at rate $k_E$, which does not depend
on the grid.

`tb_landscape.active_course.grid(..., extrapulmonary=False)` leaves the row out, as does
`tools/run_landscape_stage.py --without-extrapulmonary`.

## References

- Ragonnet R et al. (2021). *Clinical Infectious Diseases*. *Natural history of untreated TB; source of the cohorts.*
- Roper WH, Waring JJ (1955). *Follow-up of people with untreated pleurisy.*
- Tiemersma EW et al. (2011). *PLoS ONE*. *Untreated smear-positive and smear-negative TB.*
