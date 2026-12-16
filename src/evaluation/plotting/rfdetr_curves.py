"""Plot the recorded RF-DETR validation history."""

from pathlib import Path

import csv

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

from ..paths import ROOT, FIGURES_DIR
from .style import label_curve_ends, publication_style as style


CURVE_COLORS = ("#305D91", "#A54D00")


def generate(output_dir=None):
    output_dir = Path(output_dir) if output_dir is not None else FIGURES_DIR
    style()
    records = {}
    for variant in ("nano", "medium"):
        path = ROOT / f"models/rfdetr{variant}/metrics.csv"
        rows = [row for row in csv.DictReader(path.open()) if row.get("val/mAP_50")]
        records[variant] = rows
    epochs = sorted({int(row["epoch"]) for rows in records.values() for row in rows})
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.7))
    selected = {}
    for index, (variant, rows) in enumerate(records.items()):
        chosen = max(rows, key=lambda r: float(r["val/mAP_50"]))
        selected[variant] = int(chosen["epoch"])
        for ax, metric in zip(axes, ("val/mAP_50", "val/mAP_50_95")):
            ax.plot([int(row["epoch"]) for row in rows], [float(row[metric]) for row in rows],
                    color=CURVE_COLORS[index], linestyle=("-", "-.")[index],
                    linewidth=1.8, label=variant.title())
            ax.scatter(int(chosen["epoch"]), float(chosen[metric]), marker="*", s=110,
                       color=CURVE_COLORS[index], edgecolors="white", linewidths=0.6, zorder=5)
    limits = ((0.80, 1.00), (0.45, 0.65))
    for ax, title, (bottom, top) in zip(axes, ("(a) mAP@0.5", "(b) mAP@0.5:0.95"), limits):
        ax.set_xlabel("Época")
        ax.set_xticks(sorted({epochs[0], *range(10, epochs[-1], 10), epochs[-1]}))
        ax.set_xticks(range(5, epochs[-1], 10), minor=True)
        ax.set_xlim(epochs[0] - 0.5, epochs[-1] + 0.5)
        ax.set_yticks([bottom + index * 0.05 for index in range(5)])
        ax.set_ylim(bottom, top)
        ax.grid(color="#D9DEE4", alpha=0.7, linewidth=0.7)
        ax.grid(axis="x", which="minor", linestyle=":", linewidth=0.5, color="#D9DEE4")
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", which="minor", length=0)
        ax.tick_params(labelsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.2f}".replace(".", ",")))
        ax.set_title(title, fontsize=13, fontweight="bold", color="#142C41")
        label_curve_ends(ax)
    star = Line2D([], [], marker="*", linestyle="None", color="#34485C", markersize=11)
    fig.legend([star], ["Época selecionada pelo maior mAP@0.5"],
               loc="lower center", bbox_to_anchor=(0.5, 0.015), frameon=False)
    fig.subplots_adjust(left=0.06, right=0.88, bottom=0.22, top=0.90, wspace=0.56)
    output_dir.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        fig.savefig(output_dir / f"evolucao_rfdetr_validacao.{extension}", dpi=300,
                    bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    return selected


if __name__ == "__main__":
    print("Selected epochs:", generate())
