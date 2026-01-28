import pandas as pd
import config


def load_quora_data(path=config.QUORA_PATH):
    try:
        df = pd.read_csv(path)
    except FileNotFoundError:
        print(f"ОШИБКА: Файл {path} не найден.")
        exit()

    df = df.dropna()
    return df


def create_experiment_subset(quora_df):
    """
    Создает базу вопросов и тестовый набор с ground truth.
    """
    # 1. Отбираем только пары, которые являются дубликатами
    duplicates_df = quora_df[quora_df['is_duplicate'] == 1].copy()

    # 2. Создаем базу из первых вопросов в парах
    db_questions = duplicates_df[['qid1', 'question1']].copy().drop_duplicates(subset=['qid1'])
    db_questions = db_questions.rename(columns={'qid1': 'doc_id', 'question1': 'text'})

    # 3. Создаем тестовые запросы из вторых вопросов
    test_queries = duplicates_df[['qid2', 'question2']].copy().drop_duplicates(subset=['qid2'])
    test_queries = test_queries.rename(columns={'qid2': 'query_id', 'question2': 'text'})

    # 4. Создаем Ground Truth - словарь {id_тестового_вопроса: id_его_дубликата_в_базе}
    ground_truth_df = duplicates_df[['qid1', 'qid2']].copy()
    ground_truth = pd.Series(ground_truth_df.qid1.values, index=ground_truth_df.qid2).to_dict()

    # 5. Возьмем подвыборку для эксперимента
    sample_queries_df = test_queries.head(config.N_QUERIES_FOR_EXPERIMENT)

    # 6. Создаем наш корпус только из тех документов, которые есть в ground truth для нашей подвыборки
    # Это важно, чтобы корпус не был слишком большим
    relevant_doc_ids = [ground_truth[qid] for qid in sample_queries_df['query_id'].tolist() if qid in ground_truth]
    corpus_df = db_questions[db_questions['doc_id'].isin(relevant_doc_ids)].copy()

    return corpus_df, sample_queries_df, ground_truth
