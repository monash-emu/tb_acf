"""Draw a presentation schematic of the active-TB drift-diffusion landscape as an SVG.

Conceptual only: arrow lengths follow the drift formulae with illustrative values, and the two
example trajectories are simulated from the continuous model (docs/active-tb-landscape.md).
Usage: pixi run python tools/landscape_schematic.py OUT.svg
"""

import sys

import numpy as np

# Illustrative values (conceptual, not fitted)
V_LOW, V_HIGH, C, D_X, D_Y = -0.2, 0.4, 0.3, 0.05, 0.003
M = N = 6  # rows (focus), columns (extent) shown

W, H, Y0 = 1080, 730, 105  # canvas cropped to the figure (no title, no side panel)
GX, GY, CW, CH = 330, 215, 100, 90  # grid origin and cell size
GW, GH = N * CW, M * CH

BLUE, RED, INK, MUTED, GREEN = "#2f6db5", "#c8423b", "#1f2933", "#66727f", "#3c8d5a"
FONT = "Helvetica, Arial, sans-serif"


def sub(main, s, size):
    """Symbol with a subscript, e.g. v_low."""
    return f'{main}<tspan font-size="{size * 0.68:.0f}" dy="5">{s}</tspan><tspan dy="-5">\u200a</tspan>'


def text(x, y, s, size=22, fill=INK, anchor="start", weight="normal", style="normal", extra=""):
    return (f'<text x="{x}" y="{y}" font-family="{FONT}" font-size="{size}" fill="{fill}" '
            f'text-anchor="{anchor}" font-weight="{weight}" font-style="{style}" {extra}>{s}</text>')


def arrow(x1, y1, x2, y2, color, width, head=None, opacity=1.0):
    """Straight arrow drawn as a line plus a filled head (PowerPoint-friendly, no markers)."""
    head = head or max(10, 3.2 * width)
    dx, dy = x2 - x1, y2 - y1
    L = np.hypot(dx, dy)
    ux, uy = dx / L, dy / L
    bx, by = x2 - ux * head, y2 - uy * head
    px, py = -uy * head * 0.55, ux * head * 0.55
    return (f'<g opacity="{opacity}"><line x1="{x1:.1f}" y1="{y1:.1f}" x2="{bx:.1f}" y2="{by:.1f}" '
            f'stroke="{color}" stroke-width="{width}" stroke-linecap="butt"/>'
            f'<polygon points="{x2:.1f},{y2:.1f} {bx + px:.1f},{by + py:.1f} {bx - px:.1f},{by - py:.1f}" '
            f'fill="{color}"/></g>')


def mix(c1, c2, t):
    a = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(a, b))


def simulate(x0, y0, seed, want):
    """Euler-Maruyama path of the continuous model until healing (x<=0) or death (x>=1)."""
    rng = np.random.default_rng(seed)
    dt, x, y, pts = 0.01, x0, y0, [(x0, y0)]
    for _ in range(20000):
        vx = V_LOW * (1 - y) + V_HIGH * y
        x += vx * dt + np.sqrt(2 * D_X * dt) * rng.standard_normal()
        y += C * max(x, 0) * dt + np.sqrt(2 * D_Y * dt) * rng.standard_normal()
        y = min(max(y, 0.0), 1.0)
        pts.append((min(max(x, 0), 1), y))
        if x <= 0 or x >= 1:
            return pts if (x >= 1) == (want == "death") else None
    return None


def first_path(x0, y0, want, pick):
    for seed in range(5000):
        p = simulate(x0, y0, seed, want)
        if p is not None and pick(p):
            return p
    raise RuntimeError("no path found")


def to_px(x, y):
    return GX + x * GW, GY + y * GH


def path_svg(pts, color):
    pts = pts[::6] + [pts[-1]]
    d = "M " + " L ".join(f"{to_px(x, y)[0]:.1f},{to_px(x, y)[1]:.1f}" for x, y in pts)
    x, y = to_px(*pts[-1])
    return (f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2.4" stroke-linejoin="round" '
            f'opacity="0.9"/><circle cx="{to_px(*pts[0])[0]:.1f}" cy="{to_px(*pts[0])[1]:.1f}" r="6" '
            f'fill="{color}"/>')


def main(out):
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 {Y0} {W} {H}">',
         f'<rect y="{Y0}" width="{W}" height="{H}" fill="#ffffff"/>']

    # Title
    # Row tints: blue (net healing) to red (net progression), by the row's extent drift
    for i in range(M):
        yc = (i + 0.5) / M
        vx = V_LOW * (1 - yc) + V_HIGH * yc
        t = min(abs(vx) / 0.4, 1)
        fill = mix("#ffffff", "#dbe8f7" if vx < 0 else "#f7d9d6", 0.35 + 0.65 * t)
        s.append(f'<rect x="{GX}" y="{GY + i * CH}" width="{GW}" height="{CH}" fill="{fill}"/>')
    # Cell lines (the compartments)
    for j in range(1, N):
        s.append(f'<line x1="{GX + j * CW}" y1="{GY}" x2="{GX + j * CW}" y2="{GY + GH}" '
                 f'stroke="#ffffff" stroke-width="2"/>')
    for i in range(1, M):
        s.append(f'<line x1="{GX}" y1="{GY + i * CH}" x2="{GX + GW}" y2="{GY + i * CH}" '
                 f'stroke="#ffffff" stroke-width="2"/>')
    s.append(f'<rect x="{GX}" y="{GY}" width="{GW}" height="{GH}" fill="none" stroke="{MUTED}" '
             f'stroke-width="1.5"/>')

    # Extent drift arrows, one per row, centred; length and weight scale with |v_x|
    for i in range(M):
        yc = (i + 0.5) / M
        vx = V_LOW * (1 - yc) + V_HIGH * yc
        L, w = abs(vx) * 1150, 3 + abs(vx) * 22
        cy, cx = GY + (i + 0.5) * CH, GX + GW / 2
        col = BLUE if vx < 0 else RED
        x1, x2 = (cx + L / 2, cx - L / 2) if vx < 0 else (cx - L / 2, cx + L / 2)
        s.append(arrow(x1, cy, x2, cy, col, w, opacity=0.55))

    # Example trajectories (simulated)
    heal = first_path(0.02, 0.12, "heal", lambda p: 120 < len(p) < 900 and max(q[0] for q in p) > 0.3)
    die = first_path(0.02, 0.62, "death", lambda p: 250 < len(p) < 700)
    s.append(path_svg(heal, "#173f6e"))
    s.append(path_svg(die, "#7a1f1a"))

    # Pull towards the airways (focus drift c*x), above the grid
    s.append(text(GX + GW / 2, 132, "pull towards the airways", 19, INK, "middle"))
    for j in range(N):
        xc = (j + 0.5) / N
        L = 6 + C * xc * 120
        cx = GX + (j + 0.5) * CW
        s.append(arrow(cx, 152, cx, 152 + L, GREEN, 2 + 5 * xc, head=12))
    s.append(text(GX + GW + 14, 190, "c", 26, GREEN, style="italic", weight="bold"))

    # Extent axis
    s.append(arrow(GX, GY + GH + 32, GX + GW, GY + GH + 32, MUTED, 2.5, head=14))
    s.append(text(GX, GY + GH + 62, "minimal", 18, MUTED))
    s.append(text(GX + GW, GY + GH + 62, "far advanced", 18, MUTED, "end"))
    s.append(text(GX + GW / 2, GY + GH + 62, "extent", 21, INK, "middle", "bold"))

    # Focus axis (left)
    fx = 48
    s.append(arrow(fx, GY, fx, GY + GH, MUTED, 2.5, head=14))
    s.append(text(fx + 14, GY + 14, "extra-", 17, MUTED))
    s.append(text(fx + 14, GY + 34, "pulmonary", 17, MUTED))
    s.append(text(fx + 14, GY + GH - 4, "airway", 17, MUTED))
    s.append(text(fx - 14, GY + GH / 2, "focus", 21, INK, "middle", "bold",
                  extra=f'transform="rotate(-90 {fx - 14} {GY + GH / 2})"'))

    # Entry and healing at column 1
    bx, bw, bh = 95, 175, 64
    ey, hy = GY + 1.5 * CH, GY + 4.5 * CH
    for yy, label, col in ((ey, "onset", INK), (hy, "healing", BLUE)):
        s.append(f'<rect x="{bx}" y="{yy - bh / 2}" width="{bw}" height="{bh}" rx="10" fill="#ffffff" '
                 f'stroke="{col}" stroke-width="2"/>')
        s.append(text(bx + bw / 2, yy + 8, label, 22, col, "middle", "bold"))
    s.append(f'<line x1="{GX - 14}" y1="{GY + 6}" x2="{GX - 14}" y2="{GY + GH - 6}" stroke="{INK}" '
             f'stroke-width="3"/>')
    s.append(arrow(bx + bw, ey, GX - 16, ey, INK, 4))
    s.append(arrow(GX - 14, hy, bx + bw + 4, hy, BLUE, 4))

    # Diffusion: large back-and-forth on extent, small up-and-down on focus (empty corner of row 2)
    dcx, dcy = GX + 4.5 * CW, GY + 1.5 * CH
    s.append(arrow(dcx, dcy, dcx + 60, dcy, INK, 3.5, head=13))
    s.append(arrow(dcx, dcy, dcx - 60, dcy, INK, 3.5, head=13))
    vcx = GX + 5.6 * CW
    s.append(arrow(vcx, dcy, vcx, dcy - 26, INK, 3, head=11))
    s.append(arrow(vcx, dcy, vcx, dcy + 26, INK, 3, head=11))

    # Death at the right edge
    dx = GX + GW + 60
    for i in range(M):
        cy = GY + (i + 0.5) * CH
        s.append(arrow(GX + GW + 2, cy, dx - 4, cy, RED, 2.5, head=11))
    s.append(f'<rect x="{dx}" y="{GY}" width="56" height="{GH}" rx="10" fill="{RED}"/>')
    s.append(text(dx + 28, GY + GH / 2, "TB death", 22, "#ffffff", "middle", "bold",
                  extra=f'transform="rotate(90 {dx + 28} {GY + GH / 2})" dy="8"'))

    s.append("</svg>")
    with open(out, "w") as f:
        f.write("\n".join(s))


if __name__ == "__main__":
    main(sys.argv[1])
