"""Build the study graphics with Python's standard library."""

import csv
import re
from pathlib import Path
from html import escape

root = Path(__file__).resolve().parents[1]
out = root / "figures"
out.mkdir(exist_ok=True)
navy, green, rust = "#142f49", "#006f65", "#ac4417"


def label(x, y, t, size=16, color=navy, anchor="start", weight=400):
    return f'<text x="{x}" y="{y}" fill="{color}" text-anchor="{anchor}" font-size="{size}" font-weight="{weight}">{escape(str(t))}</text>'


def line(x, y, u, v, color="#d9e2ea", width=1):
    return f'<path d="M{x} {y}L{u} {v}" stroke="{color}" stroke-width="{width}"/>'


def save(name, title, note, h, body):
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 880 {h}" font-family="Arial, sans-serif"><title>{title}</title><rect width="880" height="{h}" fill="#fafcfd"/>'
        + label(30, 40, title, 23, weight=700)
        + label(30, 68, note, 16)
        + body
        + "</svg>"
    )
    (out / (name + ".svg")).write_text(svg + "\n")


with (root / "results/03_mechanism_analysis/contrasts.csv").open() as f:
    data = {
        (r["family"], r["contrast"], int(r["N"])): tuple(
            float(r[k]) for k in ["delta_pp", "lo", "hi"]
        )
        for r in csv.DictReader(f)
        if r["regime"] == "mean" and r["family"] != "primary"
    }


def curve():
    def y(v):
        return 277 - 87 * v

    body = ""
    for v in [-1, 0, 1, 2]:
        body += line(65, y(v), 830, y(v), navy if v == 0 else "#d9e2ea") + label(
            42, y(v) + 5, v, anchor="end"
        )
    for method, color, offset in [("FQI", green, -1), ("ridge", rust, 1)]:
        last = None
        for i, n in enumerate([250, 500, 1000, 2000, 4000, 8000]):
            x = 94 + 139 * i
            v, l, h = data["curve_" + method, "BSO-" + method, n]
            if last:
                body += line(*last, x, y(v), color, 3)
            last = (x, y(v))
            body += line(x, y(l), x, y(h), color, 2)
            for a in (l, h):
                body += line(x - 6, y(a), x + 6, y(a), color, 2)
            body += f'<circle cx="{x}" cy="{y(v)}" r="5" fill="{color}"/>'
            body += label(
                x,
                y(h) - 10 if offset < 0 else y(l) + 21,
                f"{v:+.2f}",
                16,
                color,
                "middle",
                700,
            )
            if offset < 0:
                body += label(x, 439, f"{n:,}", 16, anchor="middle")
    body += label(830, 215, "vs tree", 15, green, "end", 700) + label(
        830, 305, "vs ridge", 15, rust, "end", 700
    )
    save(
        "learning_curves",
        "BSO advantage in success rate (percentage points)",
        "Training episodes double at each step   /   Paired 95% intervals   /   Ridge curve added post hoc",
        461,
        body,
    )


def forest(name, title, rows, lim):
    x = lambda v: 318 + 345 * (v - lim[0]) / (lim[1] - lim[0])
    body = line(x(0), 92, x(0), 92 + 42 * len(rows), navy) + label(
        x(0), 88, 0, 13, anchor="middle"
    )
    for i, (text, f, c) in enumerate(rows):
        y = 111 + i * 42
        body += label(26, y + 6, text) + line(315, y + 21, 850, y + 21)
        for j, (n, color) in enumerate([(250, green), (2000, rust)]):
            v, l, h = data[f, c, n]
            t = y + 12 * j - 6
            body += (
                line(x(l), t, x(h), t, color, 2)
                + f'<circle cx="{x(v)}" cy="{t}" r="4" fill="{color}"/>'
            )
            body += label(755 + 89 * j, y + 6, f"{v:+.3f}", 16, color, "end", 700)
    body += label(755, 90, "250", 14, green, "end") + label(
        844, 90, "2,000", 14, rust, "end"
    )
    save(
        name,
        title,
        "Success difference in percentage points   /   Paired 95% intervals   /   Two training sizes",
        110 + 42 * len(rows),
        body,
    )


def agents():
    body = ""
    rows = (root / "results/04_alfworld/summary.txt").read_text().splitlines()[1:8]
    for i, r in enumerate(rows):
        m = r.split()[0]
        v, l, h, c, stop, calls, steps = map(float, re.findall(r"\d+\.\d+", r))
        y = 122 + i * 40
        x = lambda p: 160 + p * 7.6
        color = green if m == "bso" else navy
        body += (
            label(25, y + 5, m, 16, color)
            + line(x(l), y, x(h), y, color, 3)
            + f'<circle cx="{x(v)}" cy="{y}" r="6" fill="{color}"/>'
            + label(682, y + 5, f"{v:.1f}%", 16, color, "end", 700)
            + label(836, y + 5, f"{calls:.2f}", 16, color, "end")
        )
    for j in [0, 20, 40, 60]:
        body += label(x(j), 97, f"{j}%", 14, anchor="middle")
    body += label(836, 97, "Mean calls", 14, anchor="end")
    save(
        "alfworld_comparison",
        "ALFWorld success and use of help",
        "134 tasks   /   47 groups   /   3 seeds   /   Grouped bootstrap 95% intervals",
        397,
        body,
    )


curve()
forest(
    "matched_approximation",
    "Decomposed minus direct estimates",
    [
        (a, "matched", b)
        for a, b in [
            ("Matched ridge", "ridge_split-ridge"),
            ("Matched trees", "tree_split-FQI"),
            ("Full BSO vs 50 trees", "BSO-FQI"),
            ("Full BSO vs 92 trees", "BSO-FQI92"),
        ]
    ],
    (-0.15, 1.9),
)
forest(
    "structural_ablation",
    "Effects of the four structural rules",
    [
        (lab + " · " + name, f, c)
        for f, lab in [("removal", "Full − removed"), ("single", "Alone − none")]
        for c, name in zip(
            "ZPMR", ["Zero boundary", "Nonnegative", "Monotonicity", "Row filter"]
        )
    ],
    (-9, 9),
)
agents()
body = ""
for i, (name, line1, line2) in enumerate(
    [
        ("Observe", "Current state", "Two calls left"),
        ("Choose", "Continue for free", "or request help"),
        ("Update", "Keep both calls", "or save one for later"),
    ]
):
    x = 26 + i * 290
    body += (
        f'<rect x="{x}" y="98" width="244" height="126" rx="12" fill="#e6f3f1"/>'
        + label(x + 18, 132, name, 20, green, weight=700)
        + label(x + 18, 165, line1)
        + label(x + 18, 193, line2)
    )
    if i < 2:
        body += label(x + 266, 169, "→", 25, anchor="middle")
save(
    "overview",
    "One decision in the six-step simulator",
    "The budget limits the number of requests along each trajectory.",
    250,
    body,
)
