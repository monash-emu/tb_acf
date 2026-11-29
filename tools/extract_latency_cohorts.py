"""Extract the latency cohort data (Trauer 2016, Sloot 2014, Reichler 2018) from the papers' PDFs.

    pixi run extract-latency [--sources DIR] [--out DIR] [--overlays DIR]

The PDFs are not in the repository (publisher copyright); put them in ``data/sources/`` under the
names in ``tb_acf.latency_data.SOURCES``. The page read from each is checked against a fingerprint of
its text and vector paths first, so the data always come from the same version of the paper (the
fingerprint ignores file metadata and download stamps, which change whenever the file is saved
again or downloaded). What is extracted, and how:

- **Trauer, Figure 2, lower-left panel** ("By age group, raw data"). The figure is vector
  graphics: each Kaplan-Meier curve is a filled outline of a 0.5 pt line. The lower-right edge of
  the outline is the curve's staircase shifted by half the line width, so the step times and
  levels are read exactly from its vertices; the axes are calibrated from the tick marks and
  their labels. The figure is a redraw, so heights are only approximate (some steps are half a
  case); each step is given a whole number of cases by rounding its height to the height one
  case would make there, with the totals fixed to the published ones (``assign_events``).
- **Sloot, Figure 3**. The life table under the figure is read from the PDF's text. The < 5 and
  5-14 curves are stroked polylines (the original Kaplan-Meier plot), read exactly; cases are
  assigned to their steps as for Trauer, using the life table's numbers at risk.
- **Reichler, Table 3**. Read from the PDF's text.

Each output is written to ``--out`` (default ``data/``) stamped with the UTC time of the run, and
an overlay of the extracted steps on each figure is drawn to ``--overlays`` (default
``results/latency_extraction/``), for checking by eye. Commit the new CSVs; the overlays are not
committed.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pymupdf

from tb_acf.latency_data import (
    AGE_GROUPS,
    DATA_DIR,
    ROOT,
    SOURCES,
    SOURCES_DIR,
    TRAUER_CASES,
    TRAUER_CONTACTS,
    TRAUER_FOLLOW_UP_DAYS,
)

DAYS_PER_YEAR = 365.25
MINUS = "−"


# --- Shared helpers ------------------------------------------------------------------------------


def page_fingerprint(page: pymupdf.Page) -> str:
    """SHA-256 of a page's text blocks and vector paths (positions to 0.1 pt), leaving out the
    publisher's "Downloaded from ... on <date>" stamp."""
    blocks = [(tuple(round(v, 1) for v in b[:4]), b[4]) for b in page.get_text("blocks")
              if "Downloaded from" not in b[4]]
    paths = [(d["type"], tuple(round(v, 1) for v in d["rect"]), d.get("dashes"), d.get("fill"), d.get("color"),
              len(d["items"])) for d in page.get_drawings()]
    return hashlib.sha256(repr((blocks, paths)).encode()).hexdigest()


def open_source(key: str, sources_dir: Path) -> pymupdf.Page:
    """The page the data are read from, after checking it is the version the extraction was
    written for."""
    src = SOURCES[key]
    path = Path(sources_dir) / src.pdf
    if not path.exists():
        sys.exit(f"{path} not found: download {src.doi} and save it there.")
    page = pymupdf.open(path)[src.page]
    if (found := page_fingerprint(page)) != src.fingerprint:
        sys.exit(f"{path} page {src.page + 1} has fingerprint {found}, not {src.fingerprint}: "
                 "a different version of the paper.")
    return page


def fit_axis(ticks: list[float], labels: list[tuple[float, float]]) -> tuple[float, float]:
    """Least-squares map from page coordinate to data value, (origin, units per value).

    ``ticks`` are tick positions on the page; ``labels`` are (page position, value) of the tick
    labels. Each tick takes the value of the nearest label.
    """
    pairs = []
    for t in ticks:
        pos, value = min(labels, key=lambda lv: abs(lv[0] - t))
        if abs(pos - t) < 6:
            pairs.append((t, value))
    if len(pairs) < 3:
        raise ValueError(f"only {len(pairs)} ticks matched their labels")
    n = len(pairs)
    mt = sum(p for p, _ in pairs) / n
    mv = sum(v for _, v in pairs) / n
    scale = sum((p - mt) * (v - mv) for p, v in pairs) / sum((v - mv) ** 2 for _, v in pairs)
    origin = mt - scale * mv
    worst = max(abs(origin + scale * v - p) for p, v in pairs)
    if worst > 0.1:
        raise ValueError(f"axis ticks are not evenly spaced (worst residual {worst:.2f} pt)")
    return origin, scale


def number(text: str) -> float | None:
    """A tick label as a number ('1,600' -> 1600), or None."""
    try:
        return float(text.replace(",", "").replace(MINUS, "-"))
    except ValueError:
        return None


def assign_events(heights: list[float], single: list[float], total: int) -> list[int]:
    """Whole cases per step: each height over the height of one case there, rounded, then
    adjusted one case at a time (where the rounding was furthest off) to sum to ``total``."""
    ratio = [h / u for h, u in zip(heights, single)]
    events = [max(0, round(r)) for r in ratio]
    while sum(events) < total:
        i = max(range(len(events)), key=lambda j: ratio[j] - events[j])
        events[i] += 1
    while sum(events) > total:
        i = min((j for j in range(len(events)) if events[j] > 0), key=lambda j: ratio[j] - events[j])
        events[i] -= 1
    return events


# --- Trauer 2016, Figure 2 -----------------------------------------------------------------------

TRAUER_PANEL = pymupdf.Rect(40, 195, 275, 330)  # "By age group, raw data"
TRAUER_LINE = (0.14, 0.12, 0.13)  # fill of the black point-estimate lines (and of the axes)


def trauer_calibration(page: pymupdf.Page) -> tuple[tuple[float, float], tuple[float, float]]:
    """(x origin, pt per day), (y origin, pt per %) of the panel, from its ticks and labels."""
    rects = [d["rect"] for d in page.get_drawings()
             if d.get("fill") and _rgb(d["fill"]) == TRAUER_LINE and len(d["items"]) == 1
             and d["rect"].intersects(TRAUER_PANEL)]
    x_ticks = [(r.x0 + r.x1) / 2 for r in rects if r.width < 1 and 2.5 < r.height < 4]
    y_ticks = [(r.y0 + r.y1) / 2 for r in rects if r.height < 1 and 2.5 < r.width < 4]
    words = page.get_text("words", clip=TRAUER_PANEL)
    below = max(r.y1 for r in rects)  # x labels sit below the x ticks
    x_labels = [((w[0] + w[2]) / 2, number(w[4])) for w in words if w[1] > below and number(w[4]) is not None]
    y_labels = [((w[1] + w[3]) / 2, number(w[4])) for w in words if w[2] < min(x_ticks) - 2 and number(w[4]) is not None]
    return fit_axis(x_ticks, x_labels), fit_axis(y_ticks, y_labels)


def _rgb(colour) -> tuple[float, ...]:
    return tuple(round(c, 2) for c in colour)


def outline_staircase(items) -> tuple[list[tuple[float, float]], float]:
    """Centreline plateaus (start x, y) in pt of a step line drawn as a filled outline.

    The outline runs along the lower-right edge to the end of the line, then back along the
    upper-left edge. The lower-right edge is the centreline shifted by half the line width
    (right and down), so each forward horizontal of that edge starts a plateau. Every curve ends
    with a step at its last time: a vertical segment with a flat (butt) end, so the outline runs
    up the vertical's right side to the final level itself, across the end, and down its left
    side to the last plateau. (The all-ages panel, read this way, ends at Table 1's 11.5%.) Where
    two steps are closer than the line width the drawing has short backward segments; those are
    skipped.
    """
    pts = [items[0][1]] + [it[2] for it in items]
    half = (max(p.y for p in pts if abs(p.x - pts[0].x) < 1e-3) - min(p.y for p in pts if abs(p.x - pts[0].x) < 1e-3)) / 2
    end = max(range(len(pts)), key=lambda i: (pts[i].x, -pts[i].y))
    edge = pts[: end + 1]
    plateaus = [(a.x - half, a.y - half) for a, b in zip(edge[:-1], edge[1:]) if abs(a.y - b.y) < 1e-3 and b.x > a.x]
    # The end: up the right side of the last vertical, across its butt end (2 * half wide), then
    # down its left side to the last plateau's upper edge
    top, across, down = edge[-1], pts[end + 1], pts[end + 2]
    if not (abs(across.y - top.y) < 1e-3 and abs(top.x - across.x - 2 * half) < 1e-3
            and abs(down.x - across.x) < 1e-3 and down.y > top.y):
        raise ValueError("curve does not end with a step drawn as expected")
    plateaus.append((top.x - half, top.y))
    return plateaus, half


def extract_trauer(sources_dir: Path) -> tuple[pd.DataFrame, list]:
    """Trauer's raw Kaplan-Meier steps by age (see ``tb_acf.latency_data.trauer_steps``)."""
    page = open_source("trauer2016", sources_dir)
    (x0, x_scale), (y0, y_scale) = trauer_calibration(page)
    lines = [d for d in page.get_drawings()
             if d.get("fill") and _rgb(d["fill"]) == TRAUER_LINE and len(d["items"]) > 10
             and TRAUER_PANEL.contains(d["rect"]) and d["rect"].height < 60]
    if len(lines) != 3:
        raise ValueError(f"expected 3 curves in Trauer Figure 2, found {len(lines)}")
    # The curves end at their last time shown: < 5 first, then 5-14, then 15+ (Table 1)
    lines.sort(key=lambda d: d["rect"].x1)
    rows, marks = [], []
    for age, line in zip(AGE_GROUPS, lines):
        plateaus, _ = outline_staircase(line["items"])
        base = plateaus[0][1]
        days = [(x - x0) / x_scale for x, _ in plateaus[1:]]
        cum = [(y - base) / y_scale for _, y in plateaus[1:]]
        heights = [c - p for c, p in zip(cum, [0.0] + cum[:-1])]
        # Height of one case at each step: survival before it over the number at risk, with
        # follow-up censored at the end of 2013 after uniform enrolment over 2005-2013.
        single, k, surv = [], 0, 1.0
        n0 = TRAUER_CONTACTS[age]
        for t, h in zip(days, heights):
            at_risk = (n0 - k) * (1 - t / TRAUER_FOLLOW_UP_DAYS)
            single.append(100 * surv / at_risk)
            k += h / single[-1]
            surv -= h / 100
        events = assign_events(heights, single, TRAUER_CASES[age])
        for t, c, h, u, e in zip(days, cum, heights, single, events):
            rows.append({"age_group": age, "day": round(t, 1), "cum_pct": round(c, 3), "step_pct": round(h, 3),
                         "events": e, "fit": round(h / (e * u), 2) if e else None})
        marks += [(x, y) for x, y in plateaus[1:]]
    return pd.DataFrame(rows), marks


# --- Sloot 2014, Figure 3 ------------------------------------------------------------------------

SLOOT_PLOT = pymupdf.Rect(60, 70, 330, 260)
SLOOT_TABLE = pymupdf.Rect(30, 270, 340, 385)
SLOOT_CURVES = {"0-4": "[] 0", "5-14": "[ 5.5 2.5 ] 0"}  # dash pattern of each curve (legend)


def sloot_life_table_from(page: pymupdf.Page) -> pd.DataFrame:
    """The life table under Figure 3, from the page's text."""
    rows: dict[float, list] = {}
    for w in page.get_text("words", clip=SLOOT_TABLE):
        rows.setdefault(round((w[1] + w[3]) / 2), []).append(w)
    header = next(ws for ws in rows.values() if any(MINUS in w[4] and "." in w[4] for w in ws))
    columns = [((w[0] + w[2]) / 2, *map(float, w[4].split(MINUS))) for w in header if MINUS in w[4]]
    table = []
    for y in sorted(rows):
        ws = sorted(rows[y], key=lambda w: w[0])
        text = " ".join(w[4] for w in ws)
        kind = "at_risk" if text.startswith("At risk") else "cases" if text.startswith("TB cases") else None
        if kind is None:
            continue
        values = [w for w in ws if w[4].isdigit()]
        table.append((kind, [(min(columns, key=lambda c: abs(c[0] - (w[0] + w[2]) / 2))[1:], int(w[4])) for w in values]))
    out = []
    if len(table) != 2 * len(AGE_GROUPS):
        raise ValueError(f"expected {2 * len(AGE_GROUPS)} rows in Sloot's life table, found {len(table)}")
    for age, (at_risk, cases) in zip(AGE_GROUPS, zip(table[0::2], table[1::2])):
        assert at_risk[0] == "at_risk" and cases[0] == "cases"
        cases_by = dict(cases[1])
        for (start, end), n in at_risk[1]:
            out.append({"age_group": age, "start_year": start, "end_year": end, "at_risk": n, "cases": cases_by[(start, end)]})
    return pd.DataFrame(out)


def extract_sloot(sources_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, list]:
    """Sloot's life table and the Kaplan-Meier steps of the < 5 and 5-14 curves."""
    page = open_source("sloot2014", sources_dir)
    table = sloot_life_table_from(page)
    drawings = [d for d in page.get_drawings() if d["type"] == "s" and SLOOT_PLOT.contains(d["rect"])]
    words = page.get_text("words", clip=SLOOT_PLOT)
    x_ticks = [d["rect"].x0 for d in drawings if d["rect"].width < 0.1 and 2 < d["rect"].height < 4]
    y_ticks = [d["rect"].y0 for d in drawings if d["rect"].height < 0.1 and 2 < d["rect"].width < 4]
    x_labels = [((w[0] + w[2]) / 2, number(w[4])) for w in words if w[1] > max(y_ticks) + 5 and number(w[4]) is not None]
    y_labels = [((w[1] + w[3]) / 2, number(w[4])) for w in words if w[2] < min(x_ticks) - 2 and number(w[4]) is not None]
    (x0, x_scale), (y0, y_scale) = fit_axis(x_ticks, x_labels), fit_axis(y_ticks, y_labels)
    rows, marks = [], []
    for age, dashes in SLOOT_CURVES.items():
        curve = max((d for d in drawings if d.get("dashes") == dashes), key=lambda d: len(d["items"]))
        pts = [curve["items"][0][1]] + [it[2] for it in curve["items"]]
        if pts[0].x > pts[-1].x:
            pts.reverse()
        # Plateaus: the level of each horizontal segment from its left end; a curve drawn from
        # above zero (its first vertical drawn separately) starts from zero.
        plateaus = [(a.x, a.y) for a, b in zip(pts[:-1], pts[1:]) if abs(a.y - b.y) < 1e-3 and b.x > a.x]
        plateaus.append((pts[-1].x, pts[-1].y))
        steps, level = [], 0.0
        for x, y in plateaus:
            risk = (y - y0) / y_scale
            if risk - level > 1e-3:
                steps.append([(x - x0) / x_scale * DAYS_PER_YEAR, risk, risk - level])
                marks.append((x, y))
            level = risk
        # One case's height: survival before the step over those at risk in its life-table
        # interval (the interval's at-risk count less cases already assigned in it).
        life = table[table.age_group == age]
        single, surv = [], 1.0
        assigned: dict[float, float] = {}
        for t, risk, h in steps:
            in_interval = (life.start_year * DAYS_PER_YEAR <= max(t, 0)) & (max(t, 0) < life.end_year * DAYS_PER_YEAR)
            interval = life[in_interval].iloc[0]
            at_risk = interval.at_risk - assigned.get(interval.start_year, 0.0)
            single.append(surv / at_risk)
            assigned[interval.start_year] = assigned.get(interval.start_year, 0.0) + h / single[-1]
            surv -= h
        events = assign_events([h for *_, h in steps], single, int(life.cases.sum()))
        for (t, risk, h), u, e in zip(steps, single, events):
            rows.append({"age_group": age, "day": round(t, 1), "cum_risk": round(risk, 4), "step": round(h, 4),
                         "events": e, "fit": round(h / (e * u), 2) if e else None})
    return table, pd.DataFrame(rows), marks


# --- Reichler 2018, Table 3 ----------------------------------------------------------------------

LABEL = re.compile(rf"^(<0d|\d+|\d+[{MINUS}–-]\d+)$")


def extract_reichler(sources_dir: Path) -> pd.DataFrame:
    """Reichler's Table 3 (see ``tb_acf.latency_data.reichler_life_table``)."""
    page = open_source("reichler2018", sources_dir)
    text = page.get_text()
    if "Table 3." not in text or "499 Contacts" not in text:
        raise ValueError("Reichler Table 3 is not on the expected page")
    lines = [ln.strip() for ln in text.splitlines()]
    start = lines.index("<0d")
    rows, i = [], start
    while not lines[i].startswith("Tuberculosis registry"):
        label = lines[i]
        if not LABEL.match(label):
            raise ValueError(f"unexpected line {lines[i]!r} in Reichler Table 3")
        cases, cum = re.match(r"(\d+) \(([\d.]+)\)", lines[i + 1]).groups()
        observed, _pct, _per_1e5, risk = lines[i + 2], lines[i + 3], lines[i + 4], lines[i + 5]
        bounds = re.split(r"[–-]", label)
        first, last = (-1, -1) if label == "<0d" else (int(bounds[0]), int(bounds[-1]))
        rows.append({"interval": label.replace("–", "-"), "start_month": first, "end_month": last,
                     "cases": int(cases), "observed": int(observed.replace(" ", "")),
                     "cum_cases_pct": float(cum), "cum_risk_pct": float(risk)})
        i += 6
    table = pd.DataFrame(rows)
    # "0-12" is a subtotal of months 0 to 12: check it, then drop it
    subtotal = table[table.interval == "0-12"]
    months = table[(table.start_month == table.end_month) & (table.start_month >= 0)]
    if len(subtotal) != 1 or subtotal.cases.iloc[0] != months.cases.sum():
        raise ValueError("Reichler Table 3's 0-12 subtotal does not match its months")
    return table[table.interval != "0-12"].drop(columns="cum_cases_pct").reset_index(drop=True)


# --- Overlays ------------------------------------------------------------------------------------


def draw_overlay(key: str, clip: pymupdf.Rect, marks: list, out: Path, sources_dir: Path) -> None:
    """Draw a red circle at each extracted step on the figure and save it as a PNG."""
    page = open_source(key, sources_dir)
    for x, y in marks:
        page.draw_circle(pymupdf.Point(x, y), 1.2, color=(0.85, 0, 0), width=0.4)
    out.parent.mkdir(parents=True, exist_ok=True)
    page.get_pixmap(dpi=300, clip=clip).save(out)


# --- Main ----------------------------------------------------------------------------------------


def extract_all(sources_dir: Path = SOURCES_DIR) -> dict[str, pd.DataFrame]:
    """Every extracted table, keyed by output file prefix."""
    trauer, _ = extract_trauer(sources_dir)
    sloot_table, sloot_steps, _ = extract_sloot(sources_dir)
    return {"trauer2016_steps": trauer, "sloot2014_lifetable": sloot_table,
            "sloot2014_steps": sloot_steps, "reichler2018_lifetable": extract_reichler(sources_dir)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--sources", type=Path, default=SOURCES_DIR, help="folder holding the PDFs")
    parser.add_argument("--out", type=Path, default=DATA_DIR, help="output folder")
    parser.add_argument("--overlays", type=Path, default=ROOT / "results" / "latency_extraction")
    args = parser.parse_args()

    trauer, trauer_marks = extract_trauer(args.sources)
    sloot_table, sloot_steps, sloot_marks = extract_sloot(args.sources)
    tables = {"trauer2016_steps": trauer, "sloot2014_lifetable": sloot_table,
              "sloot2014_steps": sloot_steps, "reichler2018_lifetable": extract_reichler(args.sources)}

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    args.out.mkdir(parents=True, exist_ok=True)
    for prefix, table in tables.items():
        path = args.out / f"{prefix}_{stamp}.csv"
        table.to_csv(path, index=False)
        print(f"wrote {path} ({len(table)} rows)")
    draw_overlay("trauer2016", TRAUER_PANEL, trauer_marks, args.overlays / "trauer2016_fig2.png", args.sources)
    draw_overlay("sloot2014", SLOOT_PLOT + (-25, 0, 0, 15), sloot_marks, args.overlays / "sloot2014_fig3.png", args.sources)
    print(f"overlays in {args.overlays}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
