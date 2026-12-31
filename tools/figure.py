"""Draw the README figure from the study's own output.

    python study.py                 # writes results.json
    python tools/figure.py          # reads it, writes docs/recovery.png

Every number in the picture comes out of results.json. Nothing is drawn by hand.
Needs matplotlib, which the study itself does not, so it is not in
requirements.txt: pip install matplotlib.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
INK, MUTED, GRID = "#191919", "#666666", "#dcdfe4"
COUPLED, BASE = "#257de0", "#f47230"


def main() -> int:
    source = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results.json"
    if not source.exists():
        print(f"{source} not found. Run python study.py first.")
        return 1
    rows = json.loads(source.read_text())["recovery"]
    rows.sort(key=lambda r: r["gamma_true"])
    true = [r["gamma_true"] for r in rows]
    fitted = [r["gamma_fitted_mean"] for r in rows]
    spread = [r["gamma_fitted_sd"] for r in rows]
    base_mae = [r["base_mae"] for r in rows]
    coupled_mae = [r["coupled_mae"] for r in rows]

    fig, (left, right) = plt.subplots(1, 2, figsize=(12.0, 4.9), dpi=100)
    fig.patch.set_facecolor("white")

    for axis in (left, right):
        axis.set_facecolor("white")
        axis.grid(axis="y", color=GRID, linewidth=0.8)
        axis.set_axisbelow(True)
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)
        axis.spines["bottom"].set_color(GRID)
        axis.tick_params(colors=MUTED, length=0, labelsize=11)
        axis.set_xticks(true)
        axis.set_xlabel("coupling strength in the simulated data", color=MUTED, fontsize=11, labelpad=9)

    # Left: does the fit find the coupling, and does it invent one that is absent?
    left.plot([-0.05, 1.3], [-0.05, 1.3], color=MUTED, linewidth=1.0, linestyle=(0, (4, 3)), zorder=1)
    left.text(0.28, 1.12, "if the fit were exact", color=MUTED, fontsize=11,
              ha="left", va="center")
    left.errorbar(true, fitted, yerr=spread, color=COUPLED, linewidth=2.0,
                  marker="o", markersize=8, capsize=4, elinewidth=1.4, zorder=3)
    left.annotate(f"no coupling in the data,\n{fitted[0]:.2f} reported back",
                  xy=(0.0, fitted[0] + 0.02), xytext=(0.03, 0.46),
                  color=INK, fontsize=11.5, ha="left", va="center",
                  arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=1.0))
    left.annotate(f"a true {true[-1]:.1f} reads {fitted[-1]:.2f}:\nthe estimate is biased low",
                  xy=(true[-1] + 0.03, fitted[-1] - 0.07), xytext=(1.32, 0.40),
                  color=INK, fontsize=11.5, ha="right", va="top",
                  arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=1.0))
    left.set_xlim(-0.08, 1.36)
    left.set_ylim(-0.08, 1.33)
    left.set_yticks([0, 0.4, 0.8, 1.2])
    left.set_title("What the fit reports", color=INK, fontsize=13.5,
                   fontweight="semibold", loc="left", pad=14)
    left.set_ylabel("fitted coupling strength", color=MUTED, fontsize=11, labelpad=9)

    # Right: does it predict better on students it never saw?
    right.plot(true, base_mae, color=BASE, linewidth=2.0, marker="o", markersize=8)
    right.plot(true, coupled_mae, color=COUPLED, linewidth=2.0, marker="o", markersize=8)
    right.annotate("items treated as independent", xy=(true[-1], base_mae[-1]),
                   xytext=(1.32, base_mae[-1] + 0.0092), color=BASE, fontsize=11.5,
                   fontweight="semibold", ha="right", va="bottom")
    right.annotate("prerequisite graph used", xy=(true[-1], coupled_mae[-1]),
                   xytext=(1.32, coupled_mae[-1] - 0.0035), color=COUPLED, fontsize=11.5,
                   fontweight="semibold", ha="right", va="top")
    right.annotate("the two agree when\nthere is nothing to find",
                   xy=(0.02, base_mae[0] + 0.0015), xytext=(0.10, 0.1685),
                   color=INK, fontsize=11.5, ha="left", va="top",
                   arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=1.0))
    right.set_xlim(-0.08, 1.36)
    right.set_ylim(0.096, 0.1725)
    right.set_yticks([0.10, 0.12, 0.14, 0.16])
    right.set_title("Error on students the model never saw", color=INK, fontsize=13.5,
                    fontweight="semibold", loc="left", pad=14)
    right.set_ylabel("mean absolute error, lower is better", color=MUTED, fontsize=11, labelpad=9)

    fig.tight_layout(pad=1.9, w_pad=4.0)
    out = ROOT / "docs" / "recovery.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, facecolor="white")
    print(f"Wrote {out} from {source}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
