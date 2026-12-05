"""Two compact figures built from measured results and the service design."""

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


def architecture(path):
    fig, ax = plt.subplots(figsize=(8, 2.5))
    ax.set(xlim=(0, 10), ylim=(0, 3))
    ax.axis("off")
    for y, lane, nodes in [
        (
            2.35,
            "TRAIN",
            ["Historical feed", "Temporal split", "Fit & select", "Versioned files"],
        ),
        (
            1.45,
            "ONLINE",
            ["Payment JSON", "Validate", "Model or fallback", "Decision + score"],
        ),
        (
            0.55,
            "BATCH",
            ["CSV + row IDs", "Validate rows", "Shared scorer", "CSV + status"],
        ),
    ]:
        ax.text(0.06, y, lane, va="center", fontsize=8, weight="bold", color="#08665c")
        for i, label in enumerate(nodes):
            x = 1.25 + 2.19 * i
            ax.add_patch(
                FancyBboxPatch(
                    (x, y - 0.23),
                    1.72,
                    0.46,
                    boxstyle="round,pad=.025",
                    facecolor="#e8f3f2",
                    edgecolor="#669b9a",
                    linewidth=0.8,
                )
            )
            ax.text(x + 0.86, y, label, ha="center", va="center", fontsize=8)
            if i < 3:
                ax.annotate(
                    "",
                    xy=(x + 2.12, y),
                    xytext=(x + 1.80, y),
                    arrowprops={"arrowstyle": "->", "color": "#315063"},
                )
    fig.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def weekly(path, weeks):
    fig, ax = plt.subplots(figsize=(7.3, 1.85), layout="constrained")
    ax.plot(
        [w[0] for w in weeks],
        [100 * w[3] for w in weeks],
        ".-",
        color="#00776b",
        lw=1.4,
    )
    ax.set(
        xlabel="Seven-day window from 1 January (last window is partial)",
        ylabel="Fraud (%)",
        ylim=(0, 1),
    )
    ax.grid(axis="y", alpha=0.25)
    fig.savefig(path, dpi=140)
    plt.close(fig)
