import pandas as pd
import numpy as np
from sklearn.decomposition import TruncatedSVD, PCA
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize
from sklearn.metrics.pairwise import cosine_similarity

# ─────────────────────────────────────────────
# 1. ЗАГРУЗКА ДАННЫХ
# ─────────────────────────────────────────────
ratings = pd.read_csv(r"C:\Users\bekza\Downloads\movielens_app\ratings.csv")
movies  = pd.read_csv(r"C:\Users\bekza\Downloads\movielens_app\movies.csv")

# Очистка названий колонок на случай пробелов
ratings.columns = ratings.columns.str.strip().str.lower()
movies.columns  = movies.columns.str.strip().str.lower()

# ─────────────────────────────────────────────
# 2. USER-MOVIE MATRIX
# ─────────────────────────────────────────────
user_movie = (
    ratings
    .pivot(index="userid", columns="movieid", values="rating")
    .fillna(0)
)

# Список userId в том же порядке, что и строки матрицы
uid_list = user_movie.index.tolist()

# ─────────────────────────────────────────────
# 3. SVD — УМЕНЬШЕНИЕ РАЗМЕРНОСТИ
# ─────────────────────────────────────────────
N_COMPONENTS = 50   # больше компонент → лучше качество (было 20)
svd = TruncatedSVD(n_components=N_COMPONENTS, random_state=42)
user_features  = svd.fit_transform(user_movie)   # (users × 50)
movie_features = svd.components_.T               # (movies × 50)

# ─────────────────────────────────────────────
# 4. KMEANS CLUSTERING
# ─────────────────────────────────────────────
# BUG FIX: нормализуем перед кластеризацией,
# чтобы расстояние зависело от направления, а не от величины
user_norm = normalize(user_features)

K = 6   # можно подобрать через silhouette score
kmeans = KMeans(n_clusters=K, random_state=42, n_init=10)
user_clusters = kmeans.fit_predict(user_norm)

# BUG FIX: правильный маппинг userId → cluster
# (нельзя делать user_clusters[user_id - 1], userId не всегда = индекс!)
uid_to_cluster = dict(zip(uid_list, user_clusters))

# ─────────────────────────────────────────────
# 5. COSINE SIMILARITY — MOVIE-BASED
# ─────────────────────────────────────────────
# BUG FIX: считаем similarity по латентным факторам SVD,
# а не по сырой транспонированной матрице (было медленно и менее точно)
movie_ids       = user_movie.columns.tolist()
movie_id_to_idx = {mid: i for i, mid in enumerate(movie_ids)}
idx_to_movie_id = {i: mid for i, mid in enumerate(movie_ids)}

movie_sim_matrix = cosine_similarity(movie_features)  # (movies × movies)

# Средний рейтинг каждого фильма (для отображения в рекомендациях)
avg_ratings = (
    ratings.groupby("movieid")["rating"]
    .agg(["mean", "count"])
    .rename(columns={"mean": "avg_rating", "count": "n_ratings"})
)

# ─────────────────────────────────────────────
# 6. PCA ДЛЯ ВИЗУАЛИЗАЦИИ (2D)
# ─────────────────────────────────────────────
pca = PCA(n_components=2, random_state=42)
user_2d = pca.fit_transform(user_norm)

# ─────────────────────────────────────────────
# 7. ФУНКЦИИ РЕКОМЕНДАЦИЙ
# ─────────────────────────────────────────────

def recommend_similar_movies(movie_title: str, top_n: int = 10) -> pd.DataFrame:
    """
    Возвращает top_n фильмов похожих на movie_title
    по косинусному сходству в SVD-пространстве.
    """
    match = movies[movies["title"] == movie_title]
    if match.empty:
        # пробуем частичное совпадение
        match = movies[movies["title"].str.contains(movie_title, case=False, na=False)]
    if match.empty:
        return pd.DataFrame(columns=["title", "genres", "similarity", "avg_rating"])

    movie_id = match.iloc[0]["movieid"]

    if movie_id not in movie_id_to_idx:
        return pd.DataFrame(columns=["title", "genres", "similarity", "avg_rating"])

    idx      = movie_id_to_idx[movie_id]
    sim_row  = movie_sim_matrix[idx]

    top_idxs = np.argsort(sim_row)[::-1][1:top_n + 1]

    results = []
    for i in top_idxs:
        mid   = idx_to_movie_id[i]
        row   = movies[movies["movieid"] == mid]
        if row.empty:
            continue
        row = row.iloc[0]
        stats = avg_ratings.loc[mid] if mid in avg_ratings.index else None
        results.append({
            "title"     : row["title"],
            "genres"    : row["genres"],
            "similarity": round(float(sim_row[i]), 3),
            "avg_rating": round(stats["avg_rating"], 2) if stats is not None else None,
            "n_ratings" : int(stats["n_ratings"])       if stats is not None else 0,
        })

    return pd.DataFrame(results)


def recommend_for_user(user_id: int, top_n: int = 10) -> pd.DataFrame:
    """
    Возвращает top_n фильмов для user_id через dot-product
    пользовательского вектора и матрицы латентных факторов фильмов.

    BUG FIX: было user_clusters[user_id - 1] — неверно!
    userId ≠ позиция в массиве. Теперь используем uid_list.index().
    """
    if user_id not in uid_to_cluster:
        return pd.DataFrame(columns=["title", "genres", "pred_score", "avg_rating"])

    u_idx  = uid_list.index(user_id)
    u_vec  = user_features[u_idx]           # (50,)
    scores = movie_features @ u_vec         # (n_movies,) — скалярное произведение

    # Фильмы, которые пользователь уже смотрел
    already_rated = set(ratings[ratings["userid"] == user_id]["movieid"])

    results = []
    for rank_i in np.argsort(scores)[::-1]:
        mid = idx_to_movie_id[rank_i]
        if mid in already_rated:
            continue
        row = movies[movies["movieid"] == mid]
        if row.empty:
            continue
        row   = row.iloc[0]
        stats = avg_ratings.loc[mid] if mid in avg_ratings.index else None
        results.append({
            "title"     : row["title"],
            "genres"    : row["genres"],
            "pred_score": round(float(scores[rank_i]), 3),
            "avg_rating": round(stats["avg_rating"], 2) if stats is not None else None,
        })
        if len(results) >= top_n:
            break

    return pd.DataFrame(results)