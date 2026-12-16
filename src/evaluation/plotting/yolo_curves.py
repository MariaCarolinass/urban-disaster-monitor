"""Plot complete YOLO11/YOLO26 validation histories using the publication style."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

from ..paths import FIGURES_DIR
from .style import label_curve_ends, publication_style as style
from ..results import yolo_row, yolo_rows


CURVE_COLORS = ("#305D91", "#A54D00", "#24743E", "#8B3D7C")


def generate(output_dir=None):
    output_dir = Path(output_dir) if output_dir is not None else FIGURES_DIR
    style()
    selected = {}
    for family in ("YOLO11", "YOLO26"):
        fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.7))
        for index, variant in enumerate("nsml"):
            rows = yolo_rows(family, variant)
            assert [int(row["epoch"]) for row in rows] == list(range(1, 51))
            best = max(rows, key=lambda r: float(r["metrics/mAP50(B)"]))
            selected[family + variant] = int(best["epoch"])
            assert selected[family + variant] == yolo_row(family, variant)["epoch"]
            for ax, metric in zip(axes, ("metrics/mAP50(B)", "metrics/mAP50-95(B)")):
                ax.plot([int(r["epoch"]) for r in rows], [float(r[metric]) for r in rows],
                        color=CURVE_COLORS[index], linestyle=("-", "--", "-.", ":")[index],
                        linewidth=1.8, label=family + variant)
                ax.scatter(int(best["epoch"]), float(best[metric]), marker="*", s=110,
                           color=CURVE_COLORS[index], edgecolors="white", linewidths=0.6, zorder=5)
        for ax, title, upper_limit in zip(axes, ("(a) mAP@0.5", "(b) mAP@0.5:0.95"), (1, 0.6)):
            ax.set_xlabel("Época")
            ax.set_xticks([1, 10, 20, 30, 40, 50])
            ax.set_xticks([5, 15, 25, 35, 45], minor=True)
            ax.set_xlim(0, 51)
            ax.set_ylim(0, upper_limit)
            ax.grid(color="#D9DEE4", alpha=0.7, linewidth=0.7)
            ax.grid(axis="x", which="minor", linestyle=":", linewidth=0.5, color="#D9DEE4")
            ax.set_axisbelow(True)
            ax.tick_params(axis="x", which="minor", length=0)
            ax.tick_params(labelsize=10)
            ax.spines[["top", "right"]].set_visible(False)
            ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.1f}".replace(".", ",")))
            ax.set_title(title, fontsize=13, fontweight="bold", color="#142C41")
            label_curve_ends(ax)
        star = Line2D([], [], marker="*", linestyle="None", color="#34485C", markersize=11)
        fig.legend([star], ["Época selecionada pelo maior mAP@0.5"],
                   loc="lower center", bbox_to_anchor=(0.5, 0.015), frameon=False)
        fig.subplots_adjust(left=0.06, right=0.88, bottom=0.22, top=0.90, wspace=0.56)
        output_dir.mkdir(parents=True, exist_ok=True)
        for extension in ("png", "pdf"):
            fig.savefig(output_dir / f"evolucao_{family.lower()}_validacao.{extension}", dpi=300,
                        bbox_inches="tight", pad_inches=0.12)
        plt.close(fig)
    return selected


if __name__ == "__main__":
    print("Selected epochs:", generate())
