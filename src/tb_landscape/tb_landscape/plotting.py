"""Plots for the cohort calibration and the landscape."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.colors import hex_to_rgb, qualitative
from plotly.subplots import make_subplots

# Second colour of plotly's default sequence for the fit; observed data in plain grey
HIERARCHICAL_COLOUR = qualitative.Plotly[1]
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


def _add_own_fits(fig, times, cohort_obs, cohorts, own_curves, col):
    """Each cohort's own fitted curve and its observations, in one colour per cohort."""
    palette = qualitative.Plotly
    for k, (cid, d) in enumerate(cohort_obs.groupby("cohort_id")):
        colour = palette[k % len(palette)]
        label = f"Cohort {cid} ({cohorts.loc[cid, 'author']}, n={cohorts.loc[cid, 'cohort_size']})"
        fig.add_trace(
            go.Scatter(
                x=times,
                y=own_curves[cid],
                line=dict(color=colour, width=1),
                showlegend=False,
                hovertemplate=f"{label}, fitted<extra></extra>",
            ),
            1,
            col,
        )
        fig.add_trace(
            go.Scatter(
                x=d["time_years"],
                y=d["perc_death"] / 100.0,
                mode="markers",
                marker=dict(color=colour, size=5),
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
    own_curves: dict,
    typical_curves: np.ndarray,
    new_curves: np.ndarray,
    interval: float = 0.95,
    label: str = "O",
) -> go.Figure:
    """Observed cohorts against the hierarchical fit: each cohort's own curve, and the cohorts as a group.

    Left: each cohort's own fitted curve (``own_curves``: cohort id -> curve on ``times``, for
    example the posterior median at its own drifts) with its observations. Right: the observed
    cohorts against the typical cohort and a new cohort (``typical_curves``, ``new_curves``:
    posterior draws x times). ``cohort_obs`` needs columns cohort_id, time_years and perc_death;
    ``cohorts`` is indexed by cohort id with columns author and cohort_size (hover labels).
    ``label`` names the cohorts in the title (``"O"`` or ``"C"``).
    """
    pct = f"{interval:.0%}"
    fig = make_subplots(
        row_heights=[10],
        column_widths=[10, 10],
        rows=1,
        cols=2,
        shared_yaxes=True,
        horizontal_spacing=0.04,
        subplot_titles=(
            "Each cohort's own fit (posterior median)",
            "Typical and new cohort",
        ),
    )
    _add_own_fits(fig, times, cohort_obs, cohorts, own_curves, 1)
    _add_observed(fig, cohort_obs, cohorts, 2)
    _add_band(
        fig, times, new_curves, interval, HIERARCHICAL_COLOUR, f"New cohort, {pct}", 2
    )
    _add_band(
        fig,
        times,
        typical_curves,
        interval,
        HIERARCHICAL_COLOUR,
        f"Typical cohort, {pct}",
        2,
    )
    _add_median(
        fig, times, typical_curves, HIERARCHICAL_COLOUR, "Typical cohort, median", 2
    )

    fig.update_layout(
        title=f"Cumulative proportion dead, {label} cohorts",
        yaxis=dict(range=[0, 1], title="Cumulative proportion dead"),
        hovermode="closest",
        template="plotly_white",
        height=500,
    )
    fig.update_xaxes(title_text="Years since diagnosis")
    upper = label != "O"
    fig.update_layout(
        {
            _legend(2): dict(
                x=fig.layout.xaxis2.domain[1],
                y=(fig.layout.yaxis2.domain[1] if upper else 0.0),
                xanchor="right",
                yanchor="top" if upper else "bottom",
                bgcolor="rgba(255,255,255,0.8)",
            )
        }
    )
    return fig


def plot_landscape(frames: dict[str, pd.DataFrame], zlabel: str = "% of total") -> go.Figure:
    """Side-by-side heatmaps of landscape frames (focus rows x extent columns, as
    ``tb_landscape.landscape_stage.fit.save_fit`` makes them from ``derived.npz``), in the Coussens orientation: the
    first row (extrapulmonary, then low focus, the C end) at the top, the O end at the bottom,
    extent from minimal on the left to far advanced on the right. Each cell is labelled with its value."""
    fig = make_subplots(rows=1, cols=len(frames), subplot_titles=list(frames), horizontal_spacing=0.08)
    zmax = max(float(f.to_numpy().max()) for f in frames.values())
    for k, frame in enumerate(frames.values(), start=1):
        fig.add_trace(
            go.Heatmap(
                z=frame.to_numpy(), x=list(frame.columns), y=list(frame.index), zmin=0.0, zmax=zmax,
                colorscale="Blues", showscale=k == len(frames), colorbar=dict(title=zlabel),
                text=frame.round(1).to_numpy(), texttemplate="%{text}",
                hovertemplate="focus %{y}, extent %{x}: %{z:.2f}<extra></extra>",
            ),
            1, k,
        )
        fig.update_yaxes(autorange="reversed", type="category", title_text="focus (C end at the top, O at the bottom)" if k == 1 else None, row=1, col=k)
        fig.update_xaxes(type="category", title_text="extent (minimal to far advanced)", row=1, col=k)
    return fig
