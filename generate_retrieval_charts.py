import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.size": 16})


# ====== DANE ======
data = {
    "aggregation_adaptive": {
        "mean": {
            "precision": 0.1698214285714286,
            "recall": 0.33976190476190476,
            "map": 0.22320436507936506,
            "ndcg": 0.2826868743147905,
        }
    },
    "fixed_k_benchmark": {
        "@4": {
            "mean": {
                "precision": 0.1875,
                "recall": 0.3026190476190476,
                "map": 0.23506944444444441,
                "ndcg": 0.28302398436181064,
            }
        },
        "@8": {
            "mean": {
                "precision": 0.10625,
                "recall": 0.31476190476190474,
                "map": 0.21000992063492063,
                "ndcg": 0.26547706193839105,
            }
        },
        "@16": {
            "mean": {
                "precision": 0.05625,
                "recall": 0.33976190476190476,
                "map": 0.20646825396825394,
                "ndcg": 0.2695463809837132,
            }
        },
    },
}

# ====== PRZYGOTOWANIE ======
fixed_ks = ["@4", "@8", "@16"]

# paleta kolorów (stała dla wszystkich wykresów)
color_map = {
    "@4": "#0EA5E9",  # niebieski
    "@8": "#F59E0B",  # pomarańczowy
    "@16": "#10B981",  # zielony
    "Adaptive": "#6366F1",  # fioletowy
}

metrics_all = ["ndcg", "map", "recall", "precision"]


def collect_values(metric: str):
    fixed_vals = [data["fixed_k_benchmark"][k]["mean"][metric] for k in fixed_ks]
    adaptive_val = data["aggregation_adaptive"]["mean"][metric]
    return fixed_vals, adaptive_val


def annotate_bars(ax, bars):
    for b in bars:
        h = b.get_height()
        ax.annotate(
            f"{h:.3f}",
            (b.get_x() + b.get_width() / 2, h),
            ha="center",
            va="bottom",
            fontsize=8,
            rotation=0,
            xytext=(0, 3),
            textcoords="offset points",
        )


def plot_panel(metrics_subset, title, outfile):
    n_groups = len(metrics_subset)
    x = np.arange(n_groups)

    bw = 0.12
    gap_k = 0.06
    gap_fixed_vs_adapt = 0.10

    n_fixed = len(fixed_ks)
    offsets_fixed = (np.arange(n_fixed) - (n_fixed - 1) / 2.0) * (bw + gap_k)
    offset_adapt = offsets_fixed.max() + (bw / 2) + gap_fixed_vs_adapt

    fig, ax = plt.subplots(figsize=(15, 6))
    handles, labels = [], []

    for i, metric in enumerate(metrics_subset):
        fixed_vals, adaptive_val = collect_values(metric)

        fixed_bars = []
        for j, k in enumerate(fixed_ks):
            bar = ax.bar(
                x[i] + offsets_fixed[j],
                fixed_vals[j],
                width=bw,
                color=color_map[k],
                label=k if i == 0 else None,
            )
            fixed_bars.append(bar[0])
            if i == 0:
                handles.append(bar[0])
                labels.append(k)

        adapt_bar = ax.bar(
            x[i] + offset_adapt,
            adaptive_val,
            width=bw,
            color=color_map["Adaptive"],
            label="Adaptive" if i == 0 else None,
            hatch="//",
            edgecolor="black",
            linewidth=0.6,
        )
        if i == 0:
            handles.append(adapt_bar[0])
            labels.append("Adaptive")

        for b in fixed_bars:
            annotate_bars(ax, [b])
        annotate_bars(ax, adapt_bar)

    ax.set_xticks(x)
    pretty = {
        "ndcg": "NDCG",
        "map": "MAP",
        "recall": "Recall",
        "precision": "Precision",
    }
    ax.set_xticklabels([pretty[m] for m in metrics_subset])
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Wartość (0–1)")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(handles, labels, title="Porównanie", loc="upper right", frameon=True)

    plt.tight_layout()
    plt.savefig(outfile, dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.show()
    print(f"Zapisano: {outfile}")


# ====== WYKRESY ======
plot_panel(
    metrics_subset=["ndcg", "map"],
    # title="FIQA — NDCG i MAP: Fixed @k vs Adaptive-K (średnie)",
    title="",
    outfile="fiqa_ndcg_map_fixed_vs_adaptive.png",
)

plot_panel(
    metrics_subset=["recall", "precision"],
    # title="FIQA — Recall i Precision: Fixed @k vs Adaptive-K (średnie)",
    title="",
    outfile="fiqa_recall_precision_fixed_vs_adaptive.png",
)
