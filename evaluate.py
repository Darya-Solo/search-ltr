import config
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve
import os


def calculate_recall(predictions, ground_truth):
    """Рассчитывает Recall@k для предсказаний модели."""
    recalls = {k: 0 for k in config.EVAL_RECALL_AT}

    num_queries_with_relevant = 0
    for q_id, ranked_docs in predictions.items():
        relevant_docs = ground_truth.get(q_id)
        if not relevant_docs:
            continue

        num_queries_with_relevant += 1
        for k in recalls.keys():
            if relevant_docs in ranked_docs[:k]:
                recalls[k] += 1

    for k in recalls.keys():
        if num_queries_with_relevant > 0:
            recalls[k] /= num_queries_with_relevant

    return recalls


def find_optimal_threshold_and_plot(y_true, y_scores):
    """
    Строит PR-кривую, находит оптимальный порог по F1-score
    и сохраняет график в папку.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, y_scores)

    # Считаем F1-score
    f1_scores = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) != 0
    )

    best_idx = np.argmax(f1_scores)
    best_threshold = thresholds[best_idx]

    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, label=f'PR-curve', color='blue')
    plt.plot(recall[best_idx], precision[best_idx], marker='o', color='red', markersize=8,
             label=f'Best Threshold ({best_threshold:.2f})')

    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('PR-curve')
    plt.legend()
    plt.grid(True)

    os.makedirs('plots', exist_ok=True)
    filename = f'plots/pr_curve_thresh_{best_threshold:.2f}.png'
    plt.savefig(filename, bbox_inches='tight')
    plt.close()

    print(f"Оптимальный порог {best_threshold:.4f}.")

    return best_threshold
