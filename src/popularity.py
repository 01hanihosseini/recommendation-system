"""Popularity-based movie recommender."""

from pathlib import Path

import pandas as pd


def get_top_movies(
    movies: pd.DataFrame,
    ratings: pd.DataFrame,
    top_n: int = 10,
    m: int = 50,
) -> pd.DataFrame:
    """Return the top N movies ranked by weighted rating."""
    global_mean = ratings["rating"].mean()

    stats = (
        ratings.groupby("movieId")["rating"]
        .agg(["mean", "count"])
        .reset_index()
    )

    votes = stats["count"]
    stats["weighted_rating"] = (
        votes / (votes + m) * stats["mean"]
        + m / (votes + m) * global_mean
    )

    return (
        stats.merge(movies, on="movieId")
        .sort_values("weighted_rating", ascending=False)
        .head(top_n)
    )


if __name__ == "__main__":
    data_dir = Path(__file__).resolve().parents[1] / "data" / "raw" / "movielens"
    movies_df = pd.read_csv(data_dir / "movies.csv")
    ratings_df = pd.read_csv(data_dir / "ratings.csv")

    top_movies = get_top_movies(movies_df, ratings_df)
    print(top_movies[["title", "count", "weighted_rating"]])