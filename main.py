import pandas as pd
import config
import data_loader
from baseline import BM25Baseline
import ltr_utils
from evaluate import calculate_recall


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

    print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()
