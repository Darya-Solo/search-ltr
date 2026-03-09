import pandas as pd
import numpy as np
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import GroupKFold
import lightgbm as lgb
import config
from baseline import tokenize


def generate_ltr_dataset(queries_df, ground_truth, bm25_model):
    """Генерирует датасет с кандидатами и таргетами для LTR."""
    training_data = []
    for _, row in tqdm(queries_df.iterrows(), total=len(queries_df), desc="Генерация LTR кандидатов"):
        query_id, query_text = row['query_id'], row['text']
        tokenized_query = tokenize(query_text)
        candidate_doc_ids = bm25_model.bm25.get_top_n(
            tokenized_query, bm25_model.corpus_doc_ids_in_order, n=config.N_CANDIDATES_FROM_BM25
        )

        positive_doc_id = ground_truth.get(query_id)

        for doc_id in candidate_doc_ids:
            target = 1 if doc_id == positive_doc_id else 0
            training_data.append({'query_id': query_id, 'doc_id': doc_id, 'target': target})
    return pd.DataFrame(training_data)


def add_features(ltr_df, queries_df, corpus_df, bm25_model):
    """Добавляет признаки BM25 и семантической близости в LTR датасет."""

    # 1. Признак: BM25 score
    doc_id_to_corpus_index = {doc_id: i for i, doc_id in enumerate(bm25_model.corpus_doc_ids_in_order)}
    bm25_scores = []
    for _, row in tqdm(ltr_df.iterrows(), total=len(ltr_df), desc="Расчет BM25 scores"):
        query_text = queries_df[queries_df['query_id'] == row['query_id']]['text'].iloc[0]
        tokenized_query = tokenize(query_text)
        all_doc_scores = bm25_model.bm25.get_scores(tokenized_query)
        doc_index = doc_id_to_corpus_index.get(row['doc_id'])
        if doc_index is not None:
            bm25_scores.append(all_doc_scores[doc_index])
        else:
            bm25_scores.append(0)
    ltr_df['bm25_score'] = bm25_scores

    # 2. Признак: Семантическая близость
    sbert_model = SentenceTransformer(config.SBERT_MODEL_NAME)
    query_embeddings = sbert_model.encode(queries_df['text'].tolist(), show_progress_bar=True, convert_to_tensor=True)
    doc_embeddings = sbert_model.encode(corpus_df['text'].tolist(), show_progress_bar=True, convert_to_tensor=True)

    query_id_to_embedding = {qid: emb for qid, emb in zip(queries_df['query_id'], query_embeddings)}
    doc_id_to_embedding = {did: emb for did, emb in zip(corpus_df['doc_id'], doc_embeddings)}

    semantic_scores = []
    for _, row in tqdm(ltr_df.iterrows(), total=len(ltr_df), desc="Расчет семантики"):
        query_emb = query_id_to_embedding.get(row['query_id'])
        doc_emb = doc_id_to_embedding.get(row['doc_id'])
        if query_emb is not None and doc_emb is not None:
            score = cosine_similarity(query_emb.cpu().numpy().reshape(1, -1), doc_emb.cpu().numpy().reshape(1, -1))[0][
                0]
            semantic_scores.append(score)
        else:
            semantic_scores.append(0)
    ltr_df['semantic_score'] = semantic_scores

    return ltr_df


class LTRModel:
    """Класс для LTR модели на основе LightGBM."""

    def __init__(self):
        self.models = []
        self.features = ['bm25_score', 'semantic_score']

    def train(self, ltr_dataset_df):
        X = ltr_dataset_df[self.features]
        y = ltr_dataset_df['target']
        groups = ltr_dataset_df['query_id']
        gkf = GroupKFold(n_splits=config.LTR_N_SPLITS)

        for _, (train_idx, val_idx) in tqdm(enumerate(gkf.split(X, y, groups)), total=config.LTR_N_SPLITS,
                                            desc="Обучение моделей"):
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
            train_groups = groups.iloc[train_idx].value_counts(sort=False).tolist()
            val_groups = groups.iloc[val_idx].value_counts(sort=False).tolist()

            ranker = lgb.LGBMRanker(
                objective="lambdarank", metric="ndcg", n_estimators=config.LTR_N_ESTIMATORS,
                learning_rate=config.LTR_LEARNING_RATE, random_state=42, n_jobs=-1,
            )
            ranker.fit(
                X_train, y_train, group=train_groups, eval_set=[(X_val, y_val)],
                eval_group=[val_groups], eval_at=max(config.EVAL_RECALL_AT),
                callbacks=[lgb.early_stopping(100, verbose=False)]
            )
            self.models.append(ranker)
        return self

    def predict(self, ltr_dataset_df):
        predictions = {}
        grouped_data = ltr_dataset_df.groupby('query_id')
        for query_id, group in tqdm(grouped_data, desc="Оценка LTR"):
            avg_preds = np.mean([model.predict(group[self.features]) for model in self.models], axis=0)
            group = group.assign(score=avg_preds)
            ranked_docs = group.sort_values('score', ascending=False)['doc_id'].tolist()
            predictions[query_id] = ranked_docs[:max(config.EVAL_RECALL_AT)]
        return predictions

    def get_raw_scores(self, ltr_dataset_df):
        """Возвращает усредненные предсказания ансамбля моделей."""
        X = ltr_dataset_df[self.features]
        avg_preds = np.mean([model.predict(X) for model in self.models], axis=0)
        return avg_preds

    def predict_with_threshold(self, ltr_dataset_df, threshold):
        """
        Возвращает только те документы, чей скор превышает заданный порог.
        Если ни один документ не прошел порог, вернется пустой список.
        """
        predictions = {q_id: [] for q_id in ltr_dataset_df['query_id'].unique()}

        avg_preds = self.get_raw_scores(ltr_dataset_df)
        dataset_with_scores = ltr_dataset_df.assign(score=avg_preds)

        grouped_data = dataset_with_scores.groupby('query_id')
        for query_id, group in grouped_data:
            valid_docs = group[group['score'] >= threshold]

            ranked_docs = valid_docs.sort_values('score', ascending=False)['doc_id'].tolist()
            predictions[query_id] = ranked_docs

        return predictions
