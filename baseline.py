from rank_bm25 import BM25Okapi
from tqdm import tqdm

def tokenize(text):
    """Простая функция токенизации."""
    return str(text).lower().split()

class BM25Baseline:
    """Класс для baseline модели на основе BM25."""
    def __init__(self):
        self.bm25 = None
        self.corpus_doc_ids_in_order = None

    def fit(self, corpus_df):
        """Обучает BM25 на предоставленном корпусе."""
        tokenized_corpus = [tokenize(text) for text in tqdm(corpus_df['text'], desc="Токенизация BM25")]
        self.bm25 = BM25Okapi(tokenized_corpus)
        self.corpus_doc_ids_in_order = corpus_df['doc_id'].tolist()
        return self

    def predict(self, queries_df, n):
        """Возвращает топ-n предсказаний для каждого запроса."""
        predictions = {}
        for _, row in tqdm(queries_df.iterrows(), total=len(queries_df), desc="Оценка BM25"):
            query_text = row['text']
            tokenized_query = tokenize(query_text)
            predictions[row['query_id']] = self.bm25.get_top_n(tokenized_query, self.corpus_doc_ids_in_order, n=n)
        return predictions
