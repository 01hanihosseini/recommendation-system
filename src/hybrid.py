"""Simple hybrid recommender: genre similarity, then popularity."""

from pathlib import Path

import pandas as pd

from content_based import recommend_similar_movies
from popularity import get_top_movies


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


if __name__ == "__main__":
    data_dir = Path(__file__).resolve().parents[1] / "data" / "raw" / "movielens"
    movies_df = pd.read_csv(data_dir / "movies.csv")
    ratings_df = pd.read_csv(data_dir / "ratings.csv")

    results = recommend_hybrid(movies_df, ratings_df, "Toy Story (1995)")
    print(results[["title", "similarity_score", "weighted_rating"]])