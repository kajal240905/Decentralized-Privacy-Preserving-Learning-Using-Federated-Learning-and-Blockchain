from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


# Table 1: Per-client accuracy and confusion matrix
HOSPITALS = ["A", "B", "C", "D", "E"]
ACCURACY = [73.41, 73.60, 72.59, 72.79, 72.14]
AVG_ACCURACY = 72.91

TN = [5040, 4979, 4796, 4949, 4566]
FP = [1948, 1973, 2167, 2167, 2436]
FN = [1775, 1723, 1670, 1642, 1464]
TP = [5237, 5325, 5367, 5242, 5534]

# Table 2: Error metrics
MAE = [0.2659, 0.2640, 0.2741, 0.2721, 0.2786]
MSE = [0.2659, 0.2640, 0.2741, 0.2721, 0.2786]
RMSE = [0.5157, 0.5138, 0.5235, 0.5216, 0.5278]

# Table 3: Runtime analysis
RUNTIME_COMPONENTS = [
    "Total Training Round",
    "Local Training Time",
    "Encryption + Masking",
    "Aggregation Time",
]
RUNTIME_SECONDS = [96.55, 73.13, 22.91, 0.18]


def _set_style() -> None:
    try:
        plt.style.use("seaborn-v0_8-whitegrid")
    except OSError:
        pass


def plot_accuracy(output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(HOSPITALS, ACCURACY, color="#3b82f6", edgecolor="black", linewidth=0.7)

    ax.axhline(AVG_ACCURACY, color="#dc2626", linestyle="--", linewidth=1.5, label=f"Average ({AVG_ACCURACY:.2f}%)")
    ax.set_title("Per-Client Accuracy")
    ax.set_xlabel("Hospital")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(min(ACCURACY) - 1.5, max(ACCURACY) + 1.5)
    ax.legend()

    for bar, value in zip(bars, ACCURACY):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.05, f"{value:.2f}", ha="center", va="bottom", fontsize=9)

    fig.tight_layout()
    fig.savefig(output_dir / "accuracy_by_client.png", dpi=300)
    plt.close(fig)


def plot_confusion_counts(output_dir: Path) -> None:
    x = np.arange(len(HOSPITALS))
    width = 0.2

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.bar(x - 1.5 * width, TN, width, label="TN", color="#16a34a")
    ax.bar(x - 0.5 * width, FP, width, label="FP", color="#ea580c")
    ax.bar(x + 0.5 * width, FN, width, label="FN", color="#eab308")
    ax.bar(x + 1.5 * width, TP, width, label="TP", color="#2563eb")

    ax.set_title("Confusion Matrix Counts by Client")
    ax.set_xlabel("Hospital")
    ax.set_ylabel("Count")
    ax.set_xticks(x)
    ax.set_xticklabels(HOSPITALS)
    ax.legend(ncols=4)

    fig.tight_layout()
    fig.savefig(output_dir / "confusion_counts_by_client.png", dpi=300)
    plt.close(fig)


def plot_error_metrics(output_dir: Path) -> None:
    x = np.arange(len(HOSPITALS))
    width = 0.25

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - width, MAE, width, label="MAE", color="#9333ea")
    ax.bar(x, MSE, width, label="MSE", color="#0891b2")
    ax.bar(x + width, RMSE, width, label="RMSE", color="#f43f5e")

    ax.set_title("Error Metrics Across Clients")
    ax.set_xlabel("Hospital")
    ax.set_ylabel("Metric Value")
    ax.set_xticks(x)
    ax.set_xticklabels(HOSPITALS)
    ax.legend()

    fig.tight_layout()
    fig.savefig(output_dir / "error_metrics_by_client.png", dpi=300)
    plt.close(fig)


def plot_runtime(output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.barh(RUNTIME_COMPONENTS, RUNTIME_SECONDS, color="#0f766e", edgecolor="black", linewidth=0.7)

    ax.set_title("Runtime Execution Analysis")
    ax.set_xlabel("Time (seconds)")
    ax.invert_yaxis()

    for bar, value in zip(bars, RUNTIME_SECONDS):
        ax.text(value + 0.5, bar.get_y() + bar.get_height() / 2, f"{value:.2f}s", va="center", fontsize=9)

    fig.tight_layout()
    fig.savefig(output_dir / "runtime_breakdown.png", dpi=300)
    plt.close(fig)


def main() -> None:
    _set_style()
    output_dir = Path("latest_result_plots")
    output_dir.mkdir(parents=True, exist_ok=True)

    plot_accuracy(output_dir)
    plot_confusion_counts(output_dir)
    plot_error_metrics(output_dir)
    plot_runtime(output_dir)

    print(f"Saved plots in: {output_dir.resolve()}")


if __name__ == "__main__":
    main()