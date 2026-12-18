# Progression from infection: model structure

How the transition from *Mtb* infection to active TB is structured (TASKS D). This records the
reasoning so far: a general structure is written down first, then flows are removed one decision at
a time, as was done for the active landscape (`docs/active-tb-landscape.md`). The choice of data
source is in [`progression-from-infection-data.md`](progression-from-infection-data.md).

**Notation.** Sections 2–8 use subscripts ($\pi_I$, $\pi_C$, $\gamma_I$, $\gamma_C$, $h_L$) to tell
apart rates that could exist in either latent state while the general structure is being reduced.
They are temporary. Once the structure is settled there is one rate of each kind, and the model,
its calibration and everything after section 8 use the plain symbols listed in section 9.

## 1. Principles

1. **Fit the empirical data**: the cumulative progression curves of modern contact cohorts.
2. **No single progression philosophy built in.** The structure should be able to express the
   main positions (all risk shortly after infection; lifelong risk; clearance) through parameter
   values rather than by choosing between models.
3. **Parsimony**, behind the first two.
4. **Be explicit about what the data cannot tell apart.** Where two regimes fit the cohorts
   equally well, the downstream results are reported under both rather than letting a prior
   choose.
5. **Fix the candidate structures before fitting.** Pathways are not added until the model fits.

Principles 4 and 5 come from reviewing Horton et al. (PNAS 2023) and Schwalb et al. (PLOS Glob
Public Health 2025). In those papers, a late progression hazard of exactly zero is a structural
choice, and the share of infections that "self-clear" follows from it.

## 2. The general structure

Any number $n$ of latent states $S_1, \dots, S_n$, ordered so that $S_1$ has the highest
progression rate: steps along one scale of containment. Each state $k$ can:

- progress to active TB at rate $\pi_k$;
- clear at rate $\gamma_k$;
- move to an adjacent latent state, $S_{k-1}$ or $S_{k+1}$.

On infection, a share $\theta_k$ of people enters state $k$ (the shares sum to 1). Erlang-style
chains, early/late serial structures, fast/slow splits at infection (through the entry shares)
and loops are all special cases. Restricting moves to adjacent states excludes only jumps that
skip states, which none of these needs; with two states, as decided below, it restricts nothing.
It is also what a containment axis discretised into cells would allow (the deferred
drift-diffusion option, section 11).

Reinfection (of latent, cleared and recovered people) is a separate group of flows. It matters in
the population model, but barely in cohorts from low-incidence settings, so it is decided
separately (section 11).

**What the cohorts can identify.** A cohort observes one curve: the cumulative proportion
progressing over time. Each latent state adds at most one timescale to that curve. The cohort
curves show two: an early burst that fades over months to about two years, and a slow late tail.
With long enough follow-up there is a hint of a third quantity, whether the late tail itself
decays. Structures richer than the data can support must be reduced, and two decisions do most of
the work. They are taken in this order because the first removes the main reason for the second.

## 3. Decision 1: everyone enters the highest-risk state ($\theta_1 = 1$)

All new infections enter $S_1$. Reasons:

- **Peak risk from the outset.** The cohort curves, in every age group, show the highest
  progression risk immediately after exposure. Part of this may be co-prevalent disease found at
  contact screening, but the curves must be fitted as they are.
- **Redundancy.** Splitting entry across states produces the same cohort curves as entering $S_1$
  and moving on to lower-risk states. The data cannot identify the entry shares separately from the
  transition rates.
- **Mechanism.** Containment is something that happens to an infection after it is acquired,
  not a state that infection starts in.
- **Reinfection.** Reinfection also enters $S_1$, so new infection and reinfection are treated
  alike.

**Consequence: risk peaks at the outset, whatever the number of states.** At $t = 0$ everyone is in
$S_1$, so the progression rate is $\pi_1$. Later it is $\sum_k \pi_k p_k(t)$, where $p_k(t)$ is
the share in state $k$; since every $\pi_k \le \pi_1$ and $\sum_k p_k(t) \le 1$, it can never
exceed $\pi_1$.

This removes the main reason for serial (Erlang-style) chains: a delay before risk rises, which
needs entry into a low-risk state followed by movement towards higher risk.

Cost of this decision: structures that split people into fast and slow groups at infection, or
send a fraction straight to disease, are no longer special cases (section 8), although their cohort
curves can still be reproduced.

## 4. Decision 2: two latent states

With everyone entering at the highest risk, each further state adds one more phase of declining
risk. The cohorts show two timescales (the early burst and the late tail), so two states are
enough:

- **I** (incipient): $S_1$, recent or replicating infection, at high risk of progression;
- **C** (contained): $S_2$, infection held in check, at low or no risk of progression.

A third state would add a timescale that the cohorts cannot identify. The late tail's decay is
already only weakly identified (section 6).

**One check before this is final.** Serialisation that keeps the peak at the outset is still
possible: a chain of I stages with the same progression rate. It makes the time spent at high risk
less variable, so the early burst ends more abruptly than an exponential decline. If the two-state
fit cannot reproduce a sharp end to early progression, which the children's curves may show, this
is the extension to try. It is the only form of serialisation that decision 1 still allows.

The two-state structure, with every exit:

| Flow | Rate | Meaning |
|---|---|---|
| infection → I | share $1-\theta$ | enters at high risk |
| infection → C | share $\theta$ | enters at low risk ($\theta = 0$ by decision 1) |
| I → active | $\pi_I$ | early progression |
| I → C | $\kappa$ | containment |
| I → cleared | $\gamma_I$ | clearance before containment |
| C → active | $\pi_C$ | direct late progression |
| C → I | $\beta$ | breakdown (reactivation into replication) |
| C → cleared | $\gamma_C$ | clearance of contained infection |

## 5. Remaining redundancies

With $\theta = 0$, six rates remain. They come in redundant pairs, and only one of each pair is
needed:

- **$\pi_C$ or $\beta$: the late route to disease.** Both create a late hazard, $\pi_C$ directly
  and $\beta$ through I. The cohorts see only its level.
- **$\gamma_I$ or $\gamma_C$: where clearance happens.** Clearance from I looks like extra
  containment unless contained people go on to progress.

Each pair is redundant on cohort data whichever way the other is resolved. The late route is
decided first because it fixes what C means: a state that can itself progress ($\pi_C$), or one
that must reactivate into I first ($\beta$). Where clearance happens is then a question about
well-defined states.

## 6. Decision 3: the late route is breakdown ($\pi_C = 0$)

Contained infection never progresses directly. It breaks down into I at rate $\beta$, and from
there progresses or is contained again. Reasons:

- **Mechanism.** Disease develops only from replicating infection, so reactivation is a loss of
  containment followed by an incipient phase.
- **Risk modifiers act in one place.** Immunosuppression (HIV, anti-TNF treatment, diabetes,
  ageing) is a loss of containment: it raises $\beta$ and perhaps lowers $\kappa$.
- **Reinfection and reactivation lead to the same state.** Both are a return to replication, with
  early-phase risk.
- **One entry point into the active landscape.** Only I feeds the landscape, so there is a single
  progression flow and a single entry distribution across focus.

The cost considered: with $\pi_C$, disease from reactivation could enter the landscape with a
different focus distribution from early progression. We do not think it differs in type beyond
what an entry distribution that varies by age would capture, so this was not needed.

**The late reactivation rate.** Because each breakdown ends in progression with probability
$q = \pi_I/(\pi_I+\kappa)$, contained people progress at the rate

$$h_L = \beta\,q.$$

This is the quantity the cohorts see as the late hazard, and the one used when discussing
reactivation. With it, the competing fates have the same simple form as with a direct late rate
$\pi_C = h_L$:

- a contained person eventually reactivates rather than clears with probability
  $h_L/(h_L+\gamma_C)$;
- the lifetime risk of progression after infection is $q + (1-q)\,h_L/(h_L+\gamma_C)$.

Both are exact. The loop differs from the serial structure only through the short detour through
I, which shifts timing by a few months. Because most breakdowns are contained again, $\beta$ is
several times $h_L$ (about ten times if $q \approx 0.1$); this cycling between C and I is not
visible in the data.

How the model is parameterised in terms of $h_L$ and the fate of contained infection is in
section 10.

**$\gamma_C$ is weakly identified.** Within 5–10 years of follow-up it appears only as a slow decay
of the late hazard. It is informed from outside the cohorts (for example, long-term risk in
migrants, or reactivation under immunosuppression) or varied across scenarios (principle 4).

## 7. Decision 4: clearance is from contained infection ($\gamma_I = 0$)

Clearance happens only from C. The structure is then $\pi_I, \kappa, \beta, \gamma_C$, which is the
one in `tb_acf.parameters` (`progression_rate`, `containment_rate`,
`containment_breakdown_rate`, `clearance_rate`).

Clearance only from I is not absurd in itself. It is the "early clearance" view, and Horton et
al.'s Infection state clears directly. Combined with the loop, though, it has a hidden consequence.
A contained person can then clear only by breaking down into I, and every visit to I ends in
progression or clearance in the odds $\pi_I : \gamma_I$. So the eventual fate of contained
infection, reactivation versus clearance, would be fixed at those early-phase odds whatever
$\beta$ and $\kappa$ are: someone contained for 20 years would face the same odds as someone
infected last month. That ties the quantity the cohorts cannot identify (section 6) to rates from
the first months after infection.

With $\gamma_C$, the fate of contained infection, $h_L : \gamma_C$, is a free parameter of its own.
It can be informed from outside the cohorts or varied across scenarios (principle 4) without
changing early progression. Keeping both $\gamma_I$ and $\gamma_C$ would add a flow the cohorts
cannot separate from containment, since contained people can clear anyway.

## 8. Which structures are special cases

With $\pi_I, \kappa, \beta, \gamma_C$, the positions that matter for this project are parameter
values:

| Position | Setting |
|---|---|
| Late hazard exactly zero (Horton et al., Schwalb et al.) | $\beta = 0$ |
| Lifelong risk, no clearance (classic early/late latency, in its cohort behaviour) | $\gamma_C = 0$ |
| Clearance and a late tail | all > 0 |
| Single latent compartment | $\kappa = 0$ |

The serial early/late structure with clearance ($\pi_C$ in place of $\beta$) is not a special case,
but on cohort data it is matched by $h_L = \pi_C$.

Not special cases:

- **Splits at infection**: fast/slow groups, or a fraction progressing immediately. These are
  excluded by decision 1. Their cohort curves can be matched; what they do on reinfection cannot.
- **A built-in delay before progression is possible** (a rising progression rate after infection):
  excluded by decision 1.
- **Three or more latent states**: excluded by decision 2, except a chain of I stages if the check
  in section 4 requires it.

Not every structure in Ragonnet et al.'s comparison (Epidemics 2017) is therefore included. Those
that are excluded differ from this structure in what happens on reinfection, in delays the cohort
curves do not show, or in timescales the cohorts cannot identify, rather than in how well they can
fit cohort data.

## 9. Final symbols

With the structure settled, the subscripts are dropped:

| Temporary (sections 2–8) | Final | Meaning | Code name |
|---|---|---|---|
| $\pi_I$ | $\pi$ | progression of incipient infection | `progression_rate` |
| $\kappa$ | $\kappa$ | containment | `containment_rate` |
| $\beta$ | $\beta$ | breakdown of contained infection | `containment_breakdown_rate` |
| $\gamma_C$ | $\gamma$ | clearance of contained infection | `clearance_rate` |
| $q$ | $q$ | $\pi/(\pi+\kappa)$: share of stays in I ending in progression | derived |
| $h_L$ | $h$ | $\beta q$: late reactivation rate of contained infection | to be added |
| — | $\omega$ | $h/(h+\gamma)$: share of contained infections that eventually reactivate | to be added |

The symbols are to be recorded once, in `tb_acf/parameters.py` (the `ParameterInfo` symbol field,
currently empty for these parameters), when the progression calibration is built. This table is
then replaced by a reference to them.

## 10. Parameterising by the fate of contained infection

The quantity at the centre of the debate is what eventually happens to contained infection:
reactivation or clearance. The model makes it a parameter of its own,

$$\omega = \frac{h}{h+\gamma}, \qquad \text{equivalently } \gamma : h = (1-\omega) : \omega,$$

the share of contained infections that eventually reactivate rather than clear. It spans the whole
debate on a bounded scale:

| $\omega$ | Meaning |
|---|---|
| 0 | contained infection never reactivates: the Horton et al. / Schwalb et al. position ($\beta = 0$) |
| between 0 and 1 | clearance and late reactivation compete |
| 1 | no clearance: lifelong risk |

It also gives the lifetime risk of progression after infection directly: $q + (1-q)\,\omega$.

**What is sampled.** $\pi$, $\kappa$, $h$ and $\omega$. The breakdown and clearance rates are
computed from them before the model runs (summer4 accepts arithmetic on `Param`s):

$$\beta = h\,\frac{\pi+\kappa}{\pi}, \qquad \gamma = h\,\frac{1-\omega}{\omega}.$$

$h$ is the late hazard the cohorts see, so sampling it directly, rather than $\beta$, avoids the
strong posterior correlation between $\beta$ and $\kappa$. At $\omega = 0$ the formula for $\gamma$
breaks down; that case is set directly as $\beta = 0$.

**How $\omega$ is used, explicitly:**

- **Estimated.** A prior on $\omega$ over $[0, 1]$: flat by default. A prior designed to span a
  particular range of views is used only with a stated reason, agreed first. Posterior and prior
  are always reported side by side, so it is visible how much the cohorts say about $\omega$.
- **Fixed, as scenarios.** $\omega$ is fixed at stated values (including 0 and 1), the other
  parameters are refitted to the cohorts under each, and each fit is carried through to the
  population model and the ACF results (principle 4).

**What the cohorts can say.** The cohorts see the late hazard of the infected population, which
falls as contained people reactivate or clear, at rate $h+\gamma = h/\omega$. Low values of
$\omega$ make it fall within the follow-up, so a late tail that persists through follow-up (as in
Reichler et al.'s adults) puts a lower bound on $\omega$. Beyond that, $\omega$ is set by the prior
or the scenario. This is why scenarios refit the other parameters rather than reusing one fit.

## 11. Still to decide

- Fit the structure to the cohort curves by age, with $\omega$ both estimated and fixed at several
  values (section 10), to show what the data determine and what they do not, and check whether
  the early burst ends sharply enough (section 4).
- Reinfection: the relative susceptibility of C, cleared and recovered people, and whether
  reinfection always enters I.
- Which rates vary by age.

Deferred: a continuous containment axis with drift and diffusion, by analogy with the active
landscape. Discretised, it would be a restricted, mechanistically motivated version of the same
family of structures.
