import config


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
