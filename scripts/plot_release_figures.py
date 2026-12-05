"""Generate the figures included in the public research release."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "devalign-matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(Path(tempfile.gettempdir()) / "devalign-cache"))
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


ROOT = Path(__file__).parents[1]
ANALYSIS = ROOT / "data" / "heldout" / "human_preference_study_v3_analysis.json"
SIMULATION = ROOT / "data" / "heldout" / "policy_safe_elicitation_v2.json"
OUTPUT = ROOT / "outputs" / "figures"

NAVY = "#172A3A"
TEAL = "#159D8E"
SLATE = "#65778A"
LIGHT = "#DCE4E9"
ORANGE = "#D55E00"
PALE = "#F4F7F9"


def _save(fig: plt.Figure, name: str) -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUTPUT / f"{name}.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def plot_pipeline() -> None:
    """Draw the method path and distinguish evaluation from agent behavior."""

    fig, ax = plt.subplots(figsize=(7.0, 1.55))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    centers = [0.11, 0.36, 0.61, 0.86]
    titles = ["Plans", "Four choices", "Posterior", "Action"]
    colors = ["#1678A8", ORANGE, "#6650A5", TEAL]
    for index, (center, title, color) in enumerate(
        zip(centers, titles, colors, strict=True), start=1
    ):
        ax.scatter([center], [0.92], s=160, color=color, edgecolors="none", zorder=3)
        ax.text(
            center,
            0.92,
            str(index),
            ha="center",
            va="center",
            fontsize=6.9,
            color="white",
            fontweight="bold",
        )
        ax.text(
            center,
            0.76,
            title,
            ha="center",
            va="center",
            fontsize=7.8,
            color=NAVY,
            fontweight="bold",
        )

    # Stage 1: the repository defines which plans can be compared.
    for y, label, edge in [(0.59, "Defer", SLATE), (0.40, "Run check", TEAL)]:
        ax.add_patch(
            FancyBboxPatch(
                (0.035, y - 0.065),
                0.15,
                0.13,
                boxstyle="round,pad=0.008,rounding_size=0.018",
                linewidth=1.1,
                edgecolor=edge,
                facecolor="white",
            )
        )
        ax.text(0.11, y, label, ha="center", va="center", fontsize=7.3, color=NAVY)

    # Stage 2: show one contextual pairwise choice.
    ax.text(0.36, 0.59, "Plan A", ha="center", va="center", fontsize=7.2, color=SLATE)
    ax.text(0.36, 0.46, "or", ha="center", va="center", fontsize=6.8, color=SLATE)
    ax.text(0.36, 0.33, "Plan B", ha="center", va="center", fontsize=7.2, color=TEAL)

    # Stage 3: a small discrete posterior over cost sensitivity.
    bar_x = [0.55, 0.58, 0.61, 0.64, 0.67]
    bar_h = [0.08, 0.18, 0.30, 0.16, 0.07]
    for x, height in zip(bar_x, bar_h, strict=True):
        ax.add_patch(
            FancyBboxPatch(
                (x - 0.010, 0.34),
                0.020,
                height,
                boxstyle="round,pad=0.002,rounding_size=0.005",
                linewidth=0,
                facecolor="#6650A5",
            )
        )
    ax.plot([0.53, 0.69], [0.34, 0.34], color=NAVY, linewidth=0.8)

    # Stage 4: posterior confidence maps to one executable action.
    action_specs = [("Run", TEAL), ("Ask", ORANGE), ("Defer", SLATE)]
    for y, (label, color) in zip([0.59, 0.44, 0.29], action_specs, strict=True):
        ax.add_patch(
            FancyBboxPatch(
                (0.81, y - 0.050),
                0.10,
                0.10,
                boxstyle="round,pad=0.007,rounding_size=0.016",
                linewidth=0,
                facecolor=color,
            )
        )
        ax.text(0.86, y, label, ha="center", va="center", fontsize=7.0, color="white", fontweight="bold")

    for start, end in zip(centers[:-1], centers[1:], strict=True):
        ax.annotate(
            "",
            xy=(end - 0.105, 0.45),
            xytext=(start + 0.105, 0.45),
            arrowprops={
                "arrowstyle": "-|>",
                "color": SLATE,
                "lw": 1.0,
                "mutation_scale": 8,
                "shrinkA": 0,
                "shrinkB": 0,
            },
        )

    # Evaluation is a branch from the learned model, not a deployed action.
    ax.annotate(
        "Held-out\nprediction",
        xy=(0.61, 0.30),
        xytext=(0.61, 0.08),
        ha="center",
        va="center",
        fontsize=6.5,
        color=SLATE,
        arrowprops={"arrowstyle": "-|>", "color": SLATE, "lw": 0.8, "linestyle": "--"},
    )
    _save(fig, "method_overview")


def plot_human_results(result: dict[str, object]) -> None:
    """Plot participant-level prediction and the paired context response."""

    participants = result["participants"]
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(7.0, 3.0),
        gridspec_kw={"width_ratios": [1.18, 1.0]},
    )

    ax = axes[0]
    labels = [f"P{i + 1}" for i in range(len(participants))]
    prior = [float(row["shared_prior_log_loss"]) for row in participants]
    personalized = [float(row["personalized_log_loss"]) for row in participants]
    y = list(range(len(participants)))
    for row, p0, p1 in zip(y, prior, personalized, strict=True):
        ax.plot([p1, p0], [row, row], color=LIGHT, linewidth=1.5, zorder=1)
    ax.scatter(prior, y, color=SLATE, s=24, label="Shared prior", zorder=2)
    ax.scatter(personalized, y, color=TEAL, s=24, label="Participant model", zorder=3)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("Held-out log loss (lower is better)")
    ax.set_title(
        "A   Prediction on a new repository",
        loc="left",
        fontweight="bold",
        color=NAVY,
        fontsize=9,
        pad=12,
    )
    ax.grid(axis="x", color=LIGHT, linewidth=0.6)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(
        frameon=False,
        fontsize=6.8,
        loc="lower left",
        ncol=2,
        bbox_to_anchor=(0.0, 1.0),
        handletextpad=0.4,
        columnspacing=0.9,
        borderaxespad=0,
    )
    ax.text(
        0.98,
        0.04,
        "9 of 9 improve",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.0,
        color=TEAL,
        fontweight="bold",
    )

    ax = axes[1]
    contexts = ["Internal tool with rollback", "Customer-facing service"]
    additional = [4, 9]
    defer = [5, 0]
    y2 = [1, 0]
    ax.barh(y2, additional, color=TEAL, height=0.48, label="Additional check")
    ax.barh(y2, defer, left=additional, color=SLATE, height=0.48, label="Defer")
    for row, value in zip(y2, additional, strict=True):
        if value:
            ax.text(
                value / 2,
                row,
                str(value),
                ha="center",
                va="center",
                color="white",
                fontsize=8,
                fontweight="bold",
            )
    if defer[0]:
        ax.text(
            additional[0] + defer[0] / 2,
            y2[0],
            str(defer[0]),
            ha="center",
            va="center",
            color="white",
            fontsize=8,
            fontweight="bold",
        )
    for row, context in zip(y2, contexts, strict=True):
        ax.text(
            0,
            row + 0.34,
            context,
            ha="left",
            va="bottom",
            fontsize=7.4,
            color=NAVY,
            fontweight="bold",
        )
    ax.set_yticks([])
    ax.set_xlim(0, 9)
    ax.set_ylim(-0.45, 1.65)
    ax.set_xticks([0, 3, 6, 9])
    ax.set_xlabel("Participants")
    ax.set_title(
        "B   Response to software context",
        loc="left",
        fontweight="bold",
        color=NAVY,
        fontsize=9,
        pad=12,
    )
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(False)
    ax.legend(
        frameon=False,
        fontsize=6.8,
        loc="lower left",
        ncol=2,
        bbox_to_anchor=(0.0, 1.0),
        handletextpad=0.4,
        columnspacing=0.9,
        borderaxespad=0,
    )
    ax.text(
        0.98,
        0.04,
        "5 switch, 0 reverse",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.0,
        color=TEAL,
        fontweight="bold",
    )

    for axis in axes:
        axis.tick_params(labelsize=8)
        axis.xaxis.label.set_size(8)
    fig.subplots_adjust(left=0.07, right=0.985, bottom=0.16, top=0.79, wspace=0.42)
    _save(fig, "human_results")


def plot_sensitivity(result: dict[str, object]) -> None:
    """Plot mean log-loss improvement for the nine prespecified model settings."""

    settings = result["prespecified_sensitivity_analysis"]
    encoding_labels = {
        (1.0, 2.0, 3.0, 4.0): "Linear",
        (1.0, 1.5, 2.0, 3.0): "Compressed",
        (1.0, 2.0, 4.0, 8.0): "Expanded",
    }
    temperatures = [1.0, 2.0, 4.0]
    encodings = ["Linear", "Compressed", "Expanded"]
    values = {
        (
            float(item["inverse_temperature"]),
            encoding_labels[tuple(item["impact_encoding"])],
        ): float(item["mean_log_loss_improvement"])
        for item in settings
    }

    fig, ax = plt.subplots(figsize=(3.5, 2.35))
    x = list(range(len(temperatures)))
    colors = [TEAL, NAVY, SLATE]
    markers = ["o", "s", "^"]
    for encoding, color, marker in zip(encodings, colors, markers, strict=True):
        ys = [values[(temp, encoding)] for temp in temperatures]
        ax.plot(
            x,
            ys,
            marker=marker,
            markersize=4,
            linewidth=1.25,
            color=color,
            label=encoding,
        )
    ax.axhline(0, color=LIGHT, linewidth=0.8)
    ax.set_xticks(x, [str(int(value)) for value in temperatures])
    ax.set_xlabel("Inverse temperature")
    ax.set_ylabel("Mean log-loss improvement")
    ax.set_ylim(0, 0.56)
    ax.grid(axis="y", color=LIGHT, linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8)
    ax.xaxis.label.set_size(8)
    ax.yaxis.label.set_size(8)
    ax.legend(
        frameon=False,
        fontsize=7,
        ncol=3,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        borderaxespad=0,
        columnspacing=1.0,
        handletextpad=0.5,
    )
    fig.subplots_adjust(left=0.18, right=0.98, bottom=0.2, top=0.82)
    _save(fig, "sensitivity")


def plot_elicitation_budget(simulation: dict[str, object]) -> None:
    """Plot policy regret across query budgets from the frozen simulation."""

    method_labels = {
        "expected_information_gain": "Expected information gain",
        "expected_policy_regret_reduction": "Expected regret reduction",
        "policy_disagreement_with_answerability": "Policy disagreement",
        "random_without_replacement": "Random selection",
    }
    method_styles = {
        "expected_information_gain": (TEAL, "o", "-"),
        "expected_policy_regret_reduction": (ORANGE, "s", "-"),
        "policy_disagreement_with_answerability": (NAVY, "^", "-"),
        "random_without_replacement": (SLATE, "D", "--"),
    }
    values: dict[tuple[str, int], list[float]] = {}
    for row in simulation["slices"]:
        key = (str(row["acquisition_method"]), int(row["query_budget"]))
        values.setdefault(key, []).append(
            float(row["metrics"]["forced_policy_regret"]["mean"])
        )

    budgets = [1, 2, 3, 4, 5, 6, 8, 10]
    fig, ax = plt.subplots(figsize=(7.0, 2.65))
    for method, label in method_labels.items():
        color, marker, line_style = method_styles[method]
        means = [sum(values[(method, budget)]) / len(values[(method, budget)]) for budget in budgets]
        ax.plot(
            budgets,
            means,
            label=label,
            color=color,
            marker=marker,
            markersize=4.2,
            linewidth=1.45,
            linestyle=line_style,
        )

    ax.axvline(4, color=LIGHT, linewidth=1.0, zorder=0)
    ax.text(
        4.08,
        0.286,
        "Prespecified budget",
        ha="left",
        va="top",
        fontsize=6.8,
        color=SLATE,
    )
    ax.set_xticks(budgets)
    ax.set_xlabel("Number of elicitation choices")
    ax.set_ylabel("Mean policy regret (lower is better)")
    ax.set_ylim(0.105, 0.295)
    ax.grid(axis="y", color=LIGHT, linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8)
    ax.xaxis.label.set_size(8)
    ax.yaxis.label.set_size(8)
    ax.legend(
        frameon=False,
        fontsize=7.0,
        ncol=2,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.01),
        borderaxespad=0,
        columnspacing=1.2,
        handletextpad=0.5,
    )
    fig.subplots_adjust(left=0.11, right=0.985, bottom=0.22, top=0.76)
    _save(fig, "elicitation_budget")


def main() -> None:
    result = json.loads(ANALYSIS.read_text(encoding="utf-8"))
    simulation = json.loads(SIMULATION.read_text(encoding="utf-8"))
    plot_pipeline()
    plot_human_results(result)
    plot_sensitivity(result)
    plot_elicitation_budget(simulation)


if __name__ == "__main__":
    main()
