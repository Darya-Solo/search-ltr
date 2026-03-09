import pandas as pd
import config
import data_loader
from baseline import BM25Baseline
import ltr_utils
from evaluate import calculate_recall, find_optimal_threshold_and_plot


def main():
    """Главная функция, запускающая весь пайплайн."""

    # 1. Загрузка и подготовка данных
    quora_df = data_loader.load_quora_data()
    corpus_df, sample_queries_df, ground_truth = data_loader.create_experiment_subset(quora_df)

    # 2. Baseline модель (BM25)
    bm25_model = BM25Baseline().fit(corpus_df)
    bm25_predictions = bm25_model.predict(sample_queries_df, n=max(config.EVAL_RECALL_AT))

    # 3. LTR модель
    ltr_dataset = ltr_utils.generate_ltr_dataset(sample_queries_df, ground_truth, bm25_model)
    ltr_dataset_with_features = ltr_utils.add_features(ltr_dataset, sample_queries_df, corpus_df, bm25_model)

    ltr_model = ltr_utils.LTRModel().train(ltr_dataset_with_features)
    ltr_predictions = ltr_model.predict(ltr_dataset_with_features)

    # 4. Оценка
    bm25_recalls = calculate_recall(bm25_predictions, ground_truth)
    ltr_recalls = calculate_recall(ltr_predictions, ground_truth)

    # 5. Вывод результатов
    results_data = []
    results_data.append(['BM25 (Baseline)'] + [bm25_recalls.get(k, 0) for k in config.EVAL_RECALL_AT])
    results_data.append(['LTR (BM25 + Semantic)'] + [ltr_recalls.get(k, 0) for k in config.EVAL_RECALL_AT])

    columns = ['Model'] + [f'Recall@{k}' for k in config.EVAL_RECALL_AT]
    results_df = pd.DataFrame(results_data, columns=columns).round(3)

    print("\nМетрики без порога")
    print(results_df.to_string(index=False))

    # 6. Анализ порогов
    y_true = ltr_dataset_with_features['target'].values

    bm25_scores = ltr_dataset_with_features['bm25_score'].values
    best_bm25_threshold = find_optimal_threshold_and_plot(y_true, bm25_scores)

    ltr_scores = ltr_model.get_raw_scores(ltr_dataset_with_features)
    best_ltr_threshold = find_optimal_threshold_and_plot(y_true, ltr_scores)

    # 7. Применение порогов отсечения
    bm25_predictions_product = {}
    grouped_data = ltr_dataset_with_features.groupby('query_id')
    for q_id, group in grouped_data:
        valid_docs = group[group['bm25_score'] >= best_bm25_threshold]
        ranked_docs = valid_docs.sort_values('bm25_score', ascending=False)['doc_id'].tolist()
        bm25_predictions_product[q_id] = ranked_docs[:max(config.EVAL_RECALL_AT)]

    ltr_predictions_product = ltr_model.predict_with_threshold(ltr_dataset_with_features, threshold=best_ltr_threshold)
    for q_id in ltr_predictions_product:
        ltr_predictions_product[q_id] = ltr_predictions_product[q_id][:max(config.EVAL_RECALL_AT)]

    # 8. Финальная оценка и вывод бизнес-метрик
    bm25_recalls_thresh = calculate_recall(bm25_predictions_product, ground_truth)
    ltr_recalls_thresh = calculate_recall(ltr_predictions_product, ground_truth)

    results_data_thresh = []
    results_data_thresh.append(['BM25 with Threshold)'] + [bm25_recalls_thresh.get(k, 0) for k in config.EVAL_RECALL_AT])
    results_data_thresh.append(['LTR with Threshold'] + [ltr_recalls_thresh.get(k, 0) for k in config.EVAL_RECALL_AT])

    results_df_thresh = pd.DataFrame(results_data_thresh, columns=columns).round(3)

    print("Метрики с отсечением")
    print(results_df_thresh.to_string(index=False))

    total_queries = len(sample_queries_df)
    queries_with_answers = sum(1 for docs in ltr_predictions_product.values() if len(docs) > 0)
    print(f"При пороге {best_ltr_threshold:.2f} система дала ответ для {queries_with_answers} из {total_queries} запросов.")
    print(f"Остальным {total_queries - queries_with_answers} юзерам мы честно скажем: 'Дубликатов не найдено'.")


if __name__ == "__main__":
    main()