"""User-based collaborative filtering recommender."""

from pathlib import Path

import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


def recommend_for_user(
    movies: pd.DataFrame,
    ratings: pd.DataFrame,
    user_id: int,
    top_n: int = 10,
    n_neighbors: int = 20,
    min_votes: int = 3,
) -> pd.DataFrame:
    """Recommend unseen movies based on similar users' ratings."""
    user_item = ratings.pivot_table(
        index="userId", columns="movieId", values="rating"
    )
    if user_id not in user_item.index:
        raise ValueError(f"Unknown user: {user_id}")

    filled = user_item.fillna(0)
    scores = cosine_similarity(filled.loc[[user_id]], filled)[0]
    neighbors = (
        pd.Series(scores, index=filled.index)
        .drop(user_id)
        .sort_values(ascending=False)
        .head(n_neighbors)
    )

    neighbor_ratings = user_item.loc[neighbors.index]
    weighted_sum = neighbor_ratings.mul(neighbors, axis=0).sum()
    similarity_sum = neighbor_ratings.notna().mul(neighbors, axis=0).sum()
    predicted = weighted_sum / similarity_sum

    vote_count = neighbor_ratings.notna().sum()
    seen = user_item.loc[user_id].dropna().index
    best = (
        predicted[vote_count >= min_votes]
        .drop(seen, errors="ignore")
        .sort_values(ascending=False)
        .head(top_n)
    )

    return movies.set_index("movieId").loc[best.index].assign(
        predicted_rating=best
    )


if __name__ == "__main__":
    data_dir = Path(__file__).resolve().parents[1] / "data" / "raw" / "movielens"
    movies_df = pd.read_csv(data_dir / "movies.csv")
    ratings_df = pd.read_csv(data_dir / "ratings.csv")

    results = recommend_for_user(movies_df, ratings_df, user_id=1)
    print(results[["title", "predicted_rating"]])