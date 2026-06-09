import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix,
    precision_recall_fscore_support, accuracy_score
)
from typing import Dict, Any


def evaluate_model(y_true, y_pred, model_name: str = "Model") -> Dict[str, Any]:
    """Returns full evaluation dictionary."""
    labels = [-1, 0, 1]
    label_names = ['negative', 'neutral', 'positive']

    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None
    )
    macro_f1 = np.mean(f1)
    weighted_f1 = precision_recall_fscore_support(
        y_true, y_pred, average='weighted'
    )[2]

    cm = confusion_matrix(y_true, y_pred, labels=labels)

    report = classification_report(
        y_true, y_pred,
        labels=labels,
        target_names=label_names,
        output_dict=True
    )

    print(f"\n{'='*50}")
    print(f"  {model_name} Evaluation Results")
    print(f"{'='*50}")
    print(f"Accuracy:    {acc:.4f}")
    print(f"Macro F1:    {macro_f1:.4f}")
    print(f"Weighted F1: {weighted_f1:.4f}")
    print(f"\nPer-class metrics:")
    for i, name in enumerate(label_names):
        print(f"  {name:10s}: P={precision[i]:.3f}  R={recall[i]:.3f}  F1={f1[i]:.3f}  N={support[i]}")

    return {
        'accuracy': acc,
        'macro_f1': macro_f1,
        'weighted_f1': weighted_f1,
        'precision': dict(zip(label_names, precision)),
        'recall': dict(zip(label_names, recall)),
        'f1': dict(zip(label_names, f1)),
        'support': dict(zip(label_names, support)),
        'confusion_matrix': cm,
        'classification_report': report
    }


def plot_confusion_matrix(cm: np.ndarray, model_name: str, save_path: str = None):
    """Plot and optionally save confusion matrix."""
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues',
        xticklabels=['negative', 'neutral', 'positive'],
        yticklabels=['negative', 'neutral', 'positive'],
        ax=ax
    )
    ax.set_title(f'Confusion Matrix — {model_name}', fontsize=14, pad=15)
    ax.set_ylabel('True Label', fontsize=12)
    ax.set_xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_comparison_bar(results_ml: dict, results_dl: dict, save_path: str = None):
    """Side-by-side bar chart comparing F1 per class and overall."""
    classes = ['negative', 'neutral', 'positive', 'macro avg', 'weighted avg']

    ml_scores = [
        results_ml['f1']['negative'],
        results_ml['f1']['neutral'],
        results_ml['f1']['positive'],
        results_ml['macro_f1'],
        results_ml['weighted_f1']
    ]
    dl_scores = [
        results_dl['f1']['negative'],
        results_dl['f1']['neutral'],
        results_dl['f1']['positive'],
        results_dl['macro_f1'],
        results_dl['weighted_f1']
    ]

    x = np.arange(len(classes))
    width = 0.35

    fig, ax = plt.subplots(figsize=(12, 6))
    bars1 = ax.bar(x - width/2, ml_scores, width, label='TF-IDF + LR (ML)', color='steelblue', alpha=0.85)
    bars2 = ax.bar(x + width/2, dl_scores, width, label='Twitter-RoBERTa (DL)', color='coral', alpha=0.85)

    ax.set_ylabel('F1 Score', fontsize=12)
    ax.set_title('Model Comparison — F1 Scores by Class', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(classes, fontsize=11)
    ax.set_ylim(0, 1.1)
    ax.legend(fontsize=11)
    ax.bar_label(bars1, fmt='%.3f', padding=3, fontsize=9)
    ax.bar_label(bars2, fmt='%.3f', padding=3, fontsize=9)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
