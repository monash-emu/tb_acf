"""Plots for the cohort calibration."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.colors import hex_to_rgb, qualitative
from plotly.subplots import make_subplots

# First two colours of plotly's default sequence; observed data in plain grey
POOLED_COLOUR, HIERARCHICAL_COLOUR = qualitative.Plotly[:2]
OBSERVED_COLOUR = "grey"
BAND_ALPHA = (
    0.25  # see-through fills, so the overlapping hierarchical bands nest visibly
)


def _with_alpha(hex_colour, alpha):
    """'#636EFA', 0.3 -> 'rgba(99,110,250,0.3)'."""
    r, g, b = hex_to_rgb(hex_colour)
    return f"rgba({r},{g},{b},{alpha})"


def _legend(col):
    """Each panel has its own legend: "legend" for panel 1, "legend2" for panel 2."""
    return "legend" if col == 1 else f"legend{col}"


def _add_band(fig, times, curves, interval, colour, name, col):
    """Shade the central `interval` of the curves (draws x times) at each time."""
    tail = (1.0 - interval) / 2.0
    lower, upper = np.quantile(curves, [tail, 1.0 - tail], axis=0)
    band = dict(line=dict(width=0), hoverinfo="skip", legend=_legend(col))
    fig.add_trace(go.Scatter(x=times, y=upper, showlegend=False, **band), 1, col)
    fill = dict(fill="tonexty", fillcolor=_with_alpha(colour, BAND_ALPHA))
    fig.add_trace(go.Scatter(x=times, y=lower, name=name, **fill, **band), 1, col)


def _add_median(fig, times, curves, colour, name, col):
    median = np.median(curves, axis=0)
    line = dict(color=colour, width=2)
    trace = go.Scatter(
        x=times, y=median, line=line, name=name, hoverinfo="skip", legend=_legend(col)
    )
    fig.add_trace(trace, 1, col)


def _add_observed(fig, cohort_obs, cohorts, col):
    """One line per cohort, starting from 0 dead at time 0 (not shown in the legend)."""
    for cid, d in cohort_obs.groupby("cohort_id"):
        label = f"Cohort {cid} ({cohorts.loc[cid, 'author']}, n={cohorts.loc[cid, 'cohort_size']})"
        fig.add_trace(
            go.Scatter(
                x=[0.0, *d["time_years"]],
                y=[0.0, *(d["perc_death"] / 100.0)],
                mode="lines+markers",
                line=dict(color=OBSERVED_COLOUR, width=1),
                opacity=0.5,
                showlegend=False,
                hovertemplate=f"{label}<br>year %{{x}}: %{{y:.2f}}<extra></extra>",
            ),
            1,
            col,
        )


def plot_cohort_fits(
    times: np.ndarray,
    cohort_obs: pd.DataFrame,
    cohorts: pd.DataFrame,
    pooled_curves: np.ndarray,
    typical_curves: np.ndarray,
    new_curves: np.ndarray,
    interval: float = 0.95,
    label: str = "smear-positive",
) -> go.Figure:
    """Observed cohorts against posterior cumulative-death curves, pooled vs hierarchical.

    Each ``*_curves`` array is (posterior draws x times), on the time points ``times``.
    ``cohort_obs`` needs columns cohort_id, time_years and perc_death; ``cohorts`` is
    indexed by cohort id with columns author and cohort_size (used for hover labels).
    ``label`` names the cohorts in the title (for example their smear status).
    """
    pct = f"{interval:.0%}"
    fig = make_subplots(
        rows=1,
        cols=2,
        shared_yaxes=True,
        horizontal_spacing=0.04,
        subplot_titles=("Complete pooling", "Hierarchical"),
    )
    for col in (1, 2):
        _add_observed(fig, cohort_obs, cohorts, col)

    _add_band(fig, times, pooled_curves, interval, POOLED_COLOUR, f"Pooled, {pct}", 1)
    _add_median(fig, times, pooled_curves, POOLED_COLOUR, "Pooled, median", 1)

    _add_band(
        fig,
        times,
        new_curves,
        interval,
        HIERARCHICAL_COLOUR,
        f"Hierarchical: new cohort, {pct}",
        2,
    )
    _add_band(
        fig,
        times,
        typical_curves,
        interval,
        HIERARCHICAL_COLOUR,
        f"Hierarchical: typical cohort, {pct}",
        2,
    )
    _add_median(
        fig,
        times,
        typical_curves,
        HIERARCHICAL_COLOUR,
        "Hierarchical: typical cohort, median",
        2,
    )

    n_cohorts = cohort_obs["cohort_id"].nunique()
    fig.update_layout(
        title=f"Cumulative proportion dead: {n_cohorts} {label} cohorts",
        yaxis=dict(range=[0, 1], title="Cumulative proportion dead"),
        hovermode="closest",
        template="plotly_white",
        height=500,
    )
    fig.update_xaxes(title_text="Years since diagnosis")

    # A legend inside the bottom-right corner of each panel
    for col, xaxis in ((1, fig.layout.xaxis), (2, fig.layout.xaxis2)):
        fig.update_layout(
            {
                _legend(col): dict(
                    x=xaxis.domain[1],
                    y=0.0,
                    xanchor="right",
                    yanchor="bottom",
                    bgcolor="rgba(255,255,255,0.8)",
                )
            }
        )
    return fig
