"""Draw the paired utility contrasts from the archived bootstrap summary."""

import html
import json
from pathlib import Path


def render():
    rows = json.loads(Path("reference/summary.json").read_text())["primary"]
    labels = {
        "direct_linear": "Linear-budget FQI",
        "direct_budgetwise": "Budgetwise FQI",
        "direct_kernel": "RBF kernel FQI",
        "tabular": "Tabular FQI",
    }
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 860 320" width="860" height="320" role="img" aria-labelledby="title desc">',
        '<title id="title">BSO utility minus baseline utility</title>',
        '<desc id="desc">BSO gains against linear-budget and tabular models and loses against budgetwise and kernel models.</desc>',
        '<rect width="860" height="320" fill="#f5f8fc" rx="12"/>',
        '<g font-family="Arial, sans-serif" fill="#152b46">',
    ]

    def text(x, y, t, size=15, anchor="start", weight=400):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{html.escape(t)}</text>'
        )

    def pos(v):
        return 460 + 12000 * v

    text(26, 35, "Mean utility difference from each baseline", 21, weight=700)
    text(
        26,
        59,
        "BSO minus comparator   /   95% paired bootstrap intervals   /   20 held-out seeds",
        14,
    )
    for tick in [-0.02, -0.01, 0, 0.01, 0.02]:
        x = pos(tick)
        color = "#516580" if tick == 0 else "#dce4ee"
        svg.append(f'<path d="M{x} 81 V245" stroke="{color}" stroke-width="1.5"/>')
        text(x, 266, f"{tick:+.2f}" if tick else "0", 13, "middle")
    for j, r in enumerate(sorted(rows, key=lambda x: x["gain"])):
        y = 103 + 40 * j
        g = r["gain"]
        color = "#11685f" if g > 0 else "#b94a22"
        text(26, y + 5, labels[r["comparator"]], 15)
        svg.append(
            f'<path d="M{pos(r["lower"])} {y} H{pos(r["upper"])}" stroke="{color}" stroke-width="4" stroke-linecap="round"/>'
        )
        svg.append(
            f'<circle cx="{pos(g)}" cy="{y}" r="7" fill="{color}" stroke="white" stroke-width="1.5"/>'
        )
        text(828, y + 5, f"{g:+.6f}", 15, "end", 700)
    text(220, 296, "Favors comparator", 14, weight=700)
    text(700, 296, "Favors BSO", 14, "end", 700)
    Path("contrasts.svg").write_text("\n".join(svg + ["</g></svg>"]) + "\n")


if __name__ == "__main__":
    render()
