from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay, confusion_matrix


def save_metrics(y_true, y_pred, output_path: Path) -> dict:
    report = classification_report(y_true, y_pred, output_dict=True)
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_class_1": report["1"]["precision"],
        "recall_class_1": report["1"]["recall"],
        "f1_class_1": report["1"]["f1-score"],
    }
    pd.DataFrame([metrics]).to_csv(output_path, index=False)
    return metrics


def save_confusion_matrix(y_true, y_pred, output_path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Needs Improvement", "High Performer"])
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, colorbar=False)
    ax.set_title("Confusion Matrix")
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def save_feature_plot(df: pd.DataFrame, output_path: Path) -> None:
    grouped = df.groupby("department")["performance_score"].mean().sort_values()
    fig, ax = plt.subplots(figsize=(8, 5))
    grouped.plot(kind="bar", ax=ax)
    ax.set_title("Average Performance Score by Department")
    ax.set_ylabel("Average Performance Score")
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
