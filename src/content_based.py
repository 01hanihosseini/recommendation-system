"""Genre-based movie recommender."""

from pathlib import Path

import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


def recommend_similar_movies(
    movies: pd.DataFrame,
    title: str,
    top_n: int = 10,
) -> pd.DataFrame:
    """Return movies whose genres are most similar to the given title."""
    matches = movies.index[movies["title"] == title]
    if len(matches) == 0:
        raise ValueError(f"Movie not found: {title}")
    movie_index = matches[0]

    genre_matrix = movies["genres"].str.get_dummies(sep="|")
    scores = cosine_similarity(genre_matrix.iloc[[movie_index]], genre_matrix)[0]

    return (
        movies.assign(similarity_score=scores)
        .drop(movie_index)
        .sort_values("similarity_score", ascending=False)
        .head(top_n)
    )


if __name__ == "__main__":
    data_dir = Path(__file__).resolve().parents[1] / "data" / "raw" / "movielens"
    movies_df = pd.read_csv(data_dir / "movies.csv")

    results = recommend_similar_movies(movies_df, "Toy Story (1995)")
    print(results[["title", "similarity_score"]])