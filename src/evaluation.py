"""Tune on a validation split, then report results on the test split."""

from pathlib import Path

import pandas as pd

from collaborative import recommend_for_user
from popularity import get_top_movies
from hybrid import recommend_hybrid_for_user


def precision_recall_at_k(
    recommended: list[int], relevant: set[int], k: int = 10
) -> tuple[float, float]:
    """Return Precision@K and Recall@K for one user."""
    hits = len(set(recommended[:k]) & relevant)
    return hits / k, hits / len(relevant)


def split(ratings: pd.DataFrame, frac: float, seed: int):
    """Hold out a fraction of each user's ratings."""
    held_out = ratings.groupby("userId").sample(frac=frac, random_state=seed)
    return ratings.drop(held_out.index), held_out


def evaluate(recommend, held_out: pd.DataFrame) -> tuple[float, float]:
    """Average Precision@10 and Recall@10 over 100 users."""
    liked = held_out[held_out["rating"] >= 4].groupby("userId")["movieId"].apply(set)
    users = liked.sample(100, random_state=42)
    scores = [
        precision_recall_at_k(recommend(user_id), relevant)
        for user_id, relevant in users.items()
    ]
    precision, recall = pd.DataFrame(scores).mean()
    return precision, recall


if __name__ == "__main__":
    data_dir = Path(__file__).resolve().parents[1] / "data" / "raw" / "movielens"
    movies = pd.read_csv(data_dir / "movies.csv")
    ratings = pd.read_csv(data_dir / "ratings.csv")

    train_full, test = split(ratings, frac=0.2, seed=2026)
    train, validation = split(train_full, frac=0.25, seed=2026)

    best_score, best_config = -1.0, None
    for n_neighbors, min_votes in [(20, 3), (50, 5), (50, 10), (50, 20)]:
        precision, _ = evaluate(
            lambda user: recommend_for_user(
                movies, train, user,
                n_neighbors=n_neighbors, min_votes=min_votes,
            ).index.tolist(),
            validation,
        )
        print(f"validation: {n_neighbors=} {min_votes=} {precision=:.3f}")
        if precision > best_score:
            best_score, best_config = precision, (n_neighbors, min_votes)

    popular_ids = get_top_movies(movies, train_full, top_n=len(movies))["movieId"]

    def popular(user_id: int) -> list[int]:
        seen = set(train_full.loc[train_full["userId"] == user_id, "movieId"])
        return [movie for movie in popular_ids if movie not in seen][:10]

    def user_cf(user_id: int) -> list[int]:
        return recommend_for_user(
            movies, train_full, user_id,
            n_neighbors=best_config[0], min_votes=best_config[1],
        ).index.tolist()

    print(f"\nbest config: {best_config}")
    for name, model in [("popularity", popular), ("user_cf", user_cf)]:
        precision, recall = evaluate(model, test)
        print(f"test: {name:<10} {precision=:.3f} {recall=:.3f}")


    def hybrid(data: pd.DataFrame, alpha: float):
        return lambda user: recommend_hybrid_for_user(
            movies, data, user, alpha=alpha
        ).index.tolist()

    scores = {
        alpha: evaluate(hybrid(train, alpha), validation)[0]
        for alpha in [0.0, 0.25, 0.5, 0.75, 1.0]
    }
    for alpha, score in scores.items():
        print(f"validation: {alpha=} precision={score:.3f}")

    best_alpha = max(scores, key=scores.get)
    precision, recall = evaluate(hybrid(train_full, best_alpha), test)
    print(f"test: hybrid {best_alpha=} {precision=:.3f} {recall=:.3f}")