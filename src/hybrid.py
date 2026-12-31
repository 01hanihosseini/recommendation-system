"""Simple hybrid recommender: genre similarity, then popularity."""

from pathlib import Path

import pandas as pd

from content_based import recommend_similar_movies
from popularity import get_top_movies
from collaborative import recommend_for_user



def recommend_hybrid(
    movies: pd.DataFrame,
    ratings: pd.DataFrame,
    title: str,
    top_n: int = 10,
) -> pd.DataFrame:
    """Return similar movies, breaking ties by weighted rating."""
    similar = recommend_similar_movies(movies, title, top_n=len(movies))
    popular = get_top_movies(movies, ratings, top_n=len(movies))

    merged = similar.merge(
        popular[["movieId", "weighted_rating"]], on="movieId", how="left"
    )
    merged["weighted_rating"] = merged["weighted_rating"].fillna(
        ratings["rating"].mean()
    )

    return merged.sort_values(
        ["similarity_score", "weighted_rating"], ascending=False
    ).head(top_n)


def min_max(values: pd.Series) -> pd.Series:
    """Scale values to the 0-1 range."""
    spread = values.max() - values.min()
    if spread == 0:
        return values * 0
    return (values - values.min()) / spread


def recommend_hybrid_for_user(
    movies: pd.DataFrame,
    ratings: pd.DataFrame,
    user_id: int,
    alpha: float = 0.5,
    top_n: int = 10,
) -> pd.DataFrame:
    """Blend collaborative and popularity scores for one user."""
    candidates = recommend_for_user(
        movies, ratings, user_id,
        top_n=len(movies), n_neighbors=50, min_votes=10,
    )
    popular = get_top_movies(movies, ratings, top_n=len(movies))
    candidates = candidates.join(popular.set_index("movieId")["weighted_rating"])

    candidates["score"] = (
        alpha * min_max(candidates["predicted_rating"])
        + (1 - alpha) * min_max(candidates["weighted_rating"])
    )
    return candidates.sort_values("score", ascending=False).head(top_n)


if __name__ == "__main__":
    data_dir = Path(__file__).resolve().parents[1] / "data" / "raw" / "movielens"
    movies_df = pd.read_csv(data_dir / "movies.csv")
    ratings_df = pd.read_csv(data_dir / "ratings.csv")

    results = recommend_hybrid(movies_df, ratings_df, "Toy Story (1995)")
    print(results[["title", "similarity_score", "weighted_rating"]])