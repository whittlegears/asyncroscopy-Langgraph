"""Figures for the challenge 3.13 summary. Every number is read from a log in this folder.

Run from the repository root: .venv/bin/python submission/make_figures.py
"""

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = Path(__file__).parent
FIG = HERE / "figures"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"  # validated categorical slots 1-3
LIMIT = 0.01  # the C2 task passes when the misalignment ends below this

plt.rcParams.update(
    {
        "font.family": "Helvetica",
        "font.size": 9,
        "text.color": TEXT,
        "axes.labelcolor": TEXT,
        "axes.edgecolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

LINE = re.compile(r"^(\w+)\s+seed (\d+)\s+(ok|FAIL)\s+([\d.]+) s\s+(\{.*\})$")


def cases(path: Path) -> list[dict]:
    """One dict per scorer line: task, seed, passed, seconds and the scorer's result."""
    found = []
    for line in path.read_text().splitlines():
        m = LINE.match(line.strip())
        if m:
            found.append(
                {
                    "task": m[1],
                    "seed": int(m[2]),
                    "passed": m[3] == "ok",
                    "seconds": float(m[4]),
                    "result": json.loads(m[5]),
                }
            )
    return found


def c2_ends(path: Path) -> list[float]:
    return [c["result"]["end"] for c in cases(path) if c["task"] == "center_c2_aperture"]


def factory_diagram() -> None:
    stages = [
        ("Gather", "task brief, roles,\nsteps, workflows"),
        ("Author", "Gemma 4 31B\nwires a workflow\nwith MCP tools"),
        ("Validate", "graph, names,\nunits, loop limits"),
        ("Develop", "export one .py;\norganisers' scorer,\nseeds 1-5"),
        ("Freeze", "5 of 5 passed:\nfile hash fixed"),
        ("Holdout", "seeds 101-105,\nonce, no\nfeedback"),
    ]
    fig, ax = plt.subplots(figsize=(7.6, 1.9))
    ax.set_xlim(0, 6)
    ax.set_ylim(-0.75, 1)
    ax.axis("off")
    for i, (name, doc) in enumerate(stages):
        box = FancyBboxPatch(
            (i + 0.06, 0.05),
            0.88,
            0.9,
            boxstyle="round,pad=0,rounding_size=0.06",
            facecolor="#eef4fc" if i != 1 else "#fdeee6",
            edgecolor=MUTED,
            linewidth=0.8,
        )
        ax.add_patch(box)
        ax.text(i + 0.5, 0.78, name, ha="center", va="center", fontsize=9.5, weight="bold")
        ax.text(i + 0.5, 0.38, doc, ha="center", va="center", fontsize=6, color=MUTED, linespacing=1.15)
        if i < len(stages) - 1:
            ax.annotate(
                "",
                xy=(i + 1.06, 0.5),
                xytext=(i + 0.94, 0.5),
                arrowprops={"arrowstyle": "-|>", "color": MUTED, "lw": 0.8},
            )
    # repair loops back from Validate and Develop to Author
    for start in (2.5, 3.5):
        ax.annotate(
            "",
            xy=(1.5, 0.05),
            xytext=(start, 0.05),
            arrowprops={"arrowstyle": "-|>", "color": ORANGE, "lw": 1, "connectionstyle": "arc3,rad=-0.45"},
        )
    ax.text(
        2.5,
        -0.68,
        "problems or development results go back to the model; at most 8 candidates",
        ha="center",
        fontsize=7,
        color=ORANGE,
    )
    fig.savefig(FIG / "factory.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def c2_figure() -> None:
    record = json.loads((HERE / "factory_c2" / "center_c2_aperture.json").read_text())
    v4 = cases(HERE / "factory_c2" / "scorer_v4_1.txt")
    v5 = cases(HERE / "factory_c2" / "scorer_v5_1.txt")
    hold = cases(HERE / "factory_c2" / "scorer_v5_101.txt")

    fig, (left, right) = plt.subplots(1, 2, figsize=(7.2, 2.5), gridspec_kw={"width_ratios": [1.25, 1]})

    # left: the campaign, candidate by candidate
    for k, c in enumerate(v4):
        left.scatter(
            4 + 0.07 * (k - 2),
            c["result"]["end"],
            s=26,
            color=MUTED,
            edgecolor="white",
            linewidth=1,
            zorder=3,
        )
    for k, c in enumerate(v5):
        left.scatter(
            5 + 0.07 * (k - 2), c["result"]["end"], s=26, color=BLUE, edgecolor="white", linewidth=1, zorder=3
        )
    for k, c in enumerate(hold):
        left.scatter(
            6 + 0.07 * (k - 2), c["result"]["end"], s=26, color=BLUE, edgecolor="white", linewidth=1, zorder=3
        )
    for attempt in (1, 2, 3):
        left.text(
            attempt,
            3e-4,
            "refused by\nthe validator",
            ha="center",
            va="center",
            fontsize=6.5,
            color=MUTED,
            rotation=90,
        )
    start = [c["result"]["start"] for c in v5]
    left.axhspan(min(start), max(start), color=GRID, zorder=0)
    left.text(0.55, max(start) * 1.25, "start", fontsize=7, color=MUTED)
    left.axhline(LIMIT, color=TEXT, lw=0.8, ls=(0, (3, 2)))
    left.text(6.45, LIMIT * 1.25, "pass", fontsize=7, ha="right")
    left.set_yscale("log")
    left.set_ylim(5e-6, 1)
    left.set_xlim(0.4, 6.5)
    left.set_xticks([1, 2, 3, 4, 5, 6], ["1", "2", "3", "4", "5", "5\nholdout"])
    left.set_xlabel("candidate")
    left.set_ylabel("misalignment at the end")
    left.set_title(
        f"Gemma's C2 campaign: {record['totals']['candidates']} candidates", fontsize=9, loc="left"
    )
    left.grid(axis="y", color=GRID, lw=0.6)

    # right: the three C2 skills on the same seeds
    final = HERE / "results" / "factory_skills_seeds100-104.log"
    skills = [
        (
            "hand-wired library\nworkflow (before)",
            c2_ends(HERE / "results" / "library_workflows_seeds100-104.log"),
            ORANGE,
        ),
        (
            "Daryl's hand-\nwritten skill",
            c2_ends(HERE / "results" / "c2_daryl_handwritten_seeds100-104.log"),
            AQUA,
        ),
        ("factory, Gemma\n(shipped)", c2_ends(final), BLUE),
    ]
    for i, (_name, ends, colour) in enumerate(skills):
        right.scatter(
            [i + 0.07 * (k - 2) for k in range(len(ends))],
            ends,
            s=26,
            color=colour,
            edgecolor="white",
            linewidth=1,
            zorder=3,
        )
    right.axhline(LIMIT, color=TEXT, lw=0.8, ls=(0, (3, 2)))
    right.set_yscale("log")
    right.set_ylim(5e-6, 1)
    right.set_xlim(-0.5, 2.5)
    right.set_xticks(range(3), [s[0] for s in skills], fontsize=7)
    right.set_title("Same task, seeds 100-104", fontsize=9, loc="left")
    right.grid(axis="y", color=GRID, lw=0.6)
    fig.tight_layout()
    fig.savefig(FIG / "c2.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    factory_diagram()
    c2_figure()
    print("wrote", *sorted(p.name for p in FIG.glob("*.png")))
