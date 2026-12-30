"""Offline evaluation of recommenders with Precision@K and Recall@K."""

from pathlib import Path

import pandas as pd

from collaborative import recommend_for_user
from popularity import get_top_movies


def precision_recall_at_k(
    recommended: list[int], relevant: set[int], k: int = 10
) -> tuple[float, float]:
    """Return Precision@K and Recall@K for one user."""
    hits = len(set(recommended[:k]) & relevant)
    return hits / k, hits / len(relevant)


if __name__ == "__main__":
    data_dir = Path(__file__).resolve().parents[1] / "data" / "raw" / "movielens"
    movies = pd.read_csv(data_dir / "movies.csv")
    ratings = pd.read_csv(data_dir / "ratings.csv")

    test = ratings.groupby("userId").sample(frac=0.2, random_state=42)
    train = ratings.drop(test.index)

    liked = test[test["rating"] >= 4].groupby("userId")["movieId"].apply(set)
    sample_users = liked.sample(100, random_state=42)

    popular_ids = get_top_movies(movies, train, top_n=len(movies))["movieId"]
    results = []

    for user_id, relevant in sample_users.items():
        seen = set(train.loc[train["userId"] == user_id, "movieId"])
        popular = [movie for movie in popular_ids if movie not in seen]
        similar = recommend_for_user(
            movies, train, user_id, n_neighbors=50, min_votes=10
            ).index.tolist()
        
        for model, recommended in [("popularity", popular), ("user_cf", similar)]:
            precision, recall = precision_recall_at_k(recommended, relevant)
            results.append(
                {"model": model, "precision@10": precision, "recall@10": recall}
            )

    print(pd.DataFrame(results).groupby("model").mean())