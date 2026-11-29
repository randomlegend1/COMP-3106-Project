"""Make the charts for the report from the CSV files experiments.py saves.

Charts (saved as PNG in results/):
  accuracy_vs_games.png    accuracy after 1 to 50 games, one panel per feature set
  confidence_vs_games.png  average probability given to the right bracket after 1 to 50 games
  feature_comparison.png   accuracy with all / time only / quality only features
  confusion_matrices.png   which brackets get mixed up (all features, 1 game vs 25 games)
  tuning.png               5-fold cross-validation score for each k and max_depth

Each model keeps the same colour in every chart. The baselines are grey dashed lines.
"""

import json
import os

import matplotlib

matplotlib.use("Agg")  # save files only, no window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MODELS = ["Naive Bayes", "k-NN", "Decision tree"]
BASELINES = ["Most common bracket", "Centipawn-loss rule"]
COLOURS = {"Naive Bayes": "#2a78d6", "k-NN": "#eb6834", "Decision tree": "#1baf7a"}
BASELINE_STYLE = {"Most common bracket": ":", "Centipawn-loss rule": "--"}
GREY = "#8a8984"
TEXT = "#52514e"
FEATURE_SET_NAMES = {"all": "All features", "time": "Time only", "quality": "Move quality only"}


def setup_axes(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GREY)
    ax.tick_params(colors=TEXT, labelsize=9)
    ax.grid(axis="y", color="#e6e5e0", linewidth=0.8)
    ax.set_axisbelow(True)


def games_axis(ax, counts):
    ax.set_xscale("log")
    ax.set_xticks(counts)
    ax.set_xticklabels([str(n) for n in counts])
    ax.minorticks_off()
    ax.set_xlabel("Games combined per player", color=TEXT)


def spread_out(ys, min_gap=0.055, top=1.0):
    """Move label heights apart so labels at the end of close lines don't sit on top of each other."""
    order = np.argsort(ys)
    placed = np.array(ys, dtype=float)
    for a, b in zip(order[:-1], order[1:]):
        placed[b] = max(placed[b], placed[a] + min_gap)
    if placed.max() > top:  # pushed past the top of the chart, so move them all down a bit
        placed -= placed.max() - top
    return placed


def label_line_ends(ax, ends):
    """ends = list of (x, y, text). Writes each name just right of where its line ends."""
    heights = spread_out([y for _, y, _ in ends])
    for (x, y, text), label_y in zip(ends, heights):
        ax.annotate(text, (x, y), xytext=(x * 1.12, label_y), textcoords="data",
                    va="center", fontsize=8, color=TEXT)


def lines_by_games(several, value, ylabel, title, path, with_baselines):
    feature_sets = [fs for fs in FEATURE_SET_NAMES if fs in set(several["feature_set"])]
    fig, axes = plt.subplots(1, len(feature_sets), figsize=(4.2 * len(feature_sets), 3.6),
                             sharey=True, squeeze=False)
    counts = sorted(several["games_per_player"].unique())

    for ax, fs in zip(axes[0], feature_sets):
        part = several[several["feature_set"] == fs]
        setup_axes(ax)
        ends = []
        for name in MODELS:
            rows = part[part["model"] == name].sort_values("games_per_player")
            ax.plot(rows["games_per_player"], rows[value], color=COLOURS[name], linewidth=2,
                    marker="o", markersize=5, label=name)
            ends.append((rows["games_per_player"].iloc[-1], rows[value].iloc[-1], name))
        label_line_ends(ax, ends)
        if with_baselines:
            for name in BASELINES:
                rows = part[part["model"] == name].sort_values("games_per_player")
                ax.plot(rows["games_per_player"], rows[value], color=GREY, linewidth=1.5,
                        linestyle=BASELINE_STYLE[name], label=name)
        else:
            ax.axhline(0.25, color=GREY, linewidth=1, linestyle=":", label="Random guess (1 in 4)")
        games_axis(ax, counts)
        ax.set_xlim(counts[0] * 0.85, counts[-1] * 2.2)  # room for the labels at the end of the lines
        ax.set_ylim(0, 1)
        ax.set_title(FEATURE_SET_NAMES[fs], fontsize=10, color="#0b0b0b")

    axes[0][0].set_ylabel(ylabel, color=TEXT)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, fontsize=8)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def feature_comparison(single, several, path):
    """Grouped bars: x = feature set, one bar per model. Left: one game. Right: 25 games."""
    feature_sets = [fs for fs in FEATURE_SET_NAMES if fs in set(single["feature_set"])]
    panels = [("One game", single)]
    if not several.empty:
        n = 25 if 25 in set(several["games_per_player"]) else int(several["games_per_player"].max())
        panels.append((f"{n} games combined", several[several["games_per_player"] == n]))

    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 3.6), sharey=True, squeeze=False)
    x = np.arange(len(feature_sets))
    width = 0.26
    for ax, (title, part) in zip(axes[0], panels):
        setup_axes(ax)
        for i, name in enumerate(MODELS):
            heights = [part[(part["feature_set"] == fs) & (part["model"] == name)]["accuracy"].iloc[0]
                       for fs in feature_sets]
            bars = ax.bar(x + (i - 1) * width, heights, width - 0.03, color=COLOURS[name], label=name)
            ax.bar_label(bars, labels=[f"{h:.2f}" for h in heights], fontsize=7, color=TEXT, padding=2,
                         bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5}, zorder=4)
        # the better baseline for each feature set, as a short grey line across the group
        for j, fs in enumerate(feature_sets):
            best = part[(part["feature_set"] == fs) & (part["model"].isin(BASELINES))]["accuracy"].max()
            ax.hlines(best, j - 1.5 * width, j + 1.5 * width, color=GREY, linestyle="--", linewidth=1.5,
                      label="Best baseline" if j == 0 else None)
        ax.set_xticks(x)
        ax.set_xticklabels([FEATURE_SET_NAMES[fs] for fs in feature_sets], fontsize=9)
        ax.set_ylim(0, 1)
        ax.set_title(title, fontsize=10)

    axes[0][0].set_ylabel("Accuracy (4 brackets)", color=TEXT)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, fontsize=8)
    fig.suptitle("Which kind of features helps most?", fontsize=11)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def confusion_matrices(conf, names, path, feature_set="all"):
    """Rows = actual bracket, columns = guessed bracket. Each row shows the share of that bracket's guesses."""
    conf = conf[conf["feature_set"] == feature_set]
    game_options = [g for g in ["single", "25"] if g in set(conf["games"].astype(str))]
    if len(game_options) < 2:
        others = sorted({g for g in conf["games"].astype(str) if g != "single"}, key=int)
        game_options = ["single"] + others[-1:]

    fig, axes = plt.subplots(len(game_options), len(MODELS), figsize=(3.4 * len(MODELS), 3.2 * len(game_options)),
                             squeeze=False)
    for r, games in enumerate(game_options):
        for c, name in enumerate(MODELS):
            ax = axes[r][c]
            part = conf[(conf["games"].astype(str) == games) & (conf["model"] == name)]
            matrix = part.pivot(index="actual", columns="predicted", values="count").reindex(index=names, columns=names)
            counts = matrix.to_numpy(dtype=float)
            shares = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
            ax.imshow(shares, cmap="Blues", vmin=0, vmax=1)
            for i in range(len(names)):
                for j in range(len(names)):
                    ax.text(j, i, f"{shares[i, j]:.0%}", ha="center", va="center", fontsize=8,
                            color="white" if shares[i, j] > 0.55 else "#0b0b0b")
            ax.set_xticks(range(len(names)))
            ax.set_yticks(range(len(names)))
            ax.set_xticklabels(names, fontsize=7, rotation=30)
            ax.set_yticklabels(names, fontsize=7)
            when = "1 game" if games == "single" else f"{games} games"
            ax.set_title(f"{name}, {when}", fontsize=9)
            if c == 0:
                ax.set_ylabel("Actual bracket", fontsize=8)
            if r == len(game_options) - 1:
                ax.set_xlabel("Guessed bracket", fontsize=8)

    fig.suptitle(f"Confusion matrices ({FEATURE_SET_NAMES[feature_set].lower()}), share of each actual bracket",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def tuning_chart(tuning, path):
    """Left: k for k-NN. Right: max_depth for the tree. One line per feature set."""
    styles = {"all": "-", "time": "--", "quality": ":"}
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, (model, setting) in zip(axes, [("k-NN", "k"), ("Decision tree", "max_depth")]):
        setup_axes(ax)
        part = tuning[tuning["model"] == model]
        for fs, rows in part.groupby("feature_set", sort=False):
            rows = rows.sort_values("value")
            ax.plot(rows["value"], rows["cv_macro_f1"], color=COLOURS[model], linestyle=styles.get(fs, "-"),
                    linewidth=2, marker="o", markersize=4, label=FEATURE_SET_NAMES.get(fs, fs))
            best = rows.loc[rows["cv_macro_f1"].idxmax()]
            ax.plot(best["value"], best["cv_macro_f1"], marker="o", markersize=9, markerfacecolor="none",
                    markeredgecolor="#0b0b0b", linestyle="none")
        if setting == "k":
            ax.set_xscale("log")
            values = sorted(part["value"].unique())
            ax.set_xticks(values)
            ax.set_xticklabels([str(int(v)) for v in values])
            ax.minorticks_off()
        ax.set_xlabel(setting, color=TEXT)
        ax.set_title(f"{model}: picking {setting}", fontsize=10)
        ax.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("Macro F1 (5-fold, training players)", color=TEXT)
    fig.suptitle("Tuning with 5-fold cross-validation (circled = picked)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    results_dir = "results"

    def read(name):
        return pd.read_csv(os.path.join(results_dir, name))

    single = read("all_models_single_game.csv")
    several = read("all_models_several_games.csv")
    tuning = read("tuning.csv")
    conf = read("confusion_matrices.csv")
    with open(os.path.join(results_dir, "experiments_summary.json")) as f:
        names = json.load(f)["bracket_names"]

    out = lambda name: os.path.join(results_dir, name)
    if not several.empty:
        lines_by_games(several, "accuracy", "Accuracy (4 brackets)",
                       "Accuracy after combining more games", out("accuracy_vs_games.png"), with_baselines=True)
        lines_by_games(several, "prob_right_bracket", "Average probability on the right bracket",
                       "How sure the models are of the right bracket", out("confidence_vs_games.png"),
                       with_baselines=False)
    feature_comparison(single, several, out("feature_comparison.png"))
    confusion_matrices(conf, names, out("confusion_matrices.png"))
    tuning_chart(tuning, out("tuning.png"))
    print(f"Saved the charts to {results_dir}/")


if __name__ == "__main__":
    main()
