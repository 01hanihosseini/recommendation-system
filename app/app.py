"""Streamlit interface for the movie recommender."""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from collaborative import recommend_for_user
from hybrid import recommend_hybrid
from popularity import get_top_movies


@st.cache_data
def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    data_dir = ROOT / "data" / "raw" / "movielens"
    movies = pd.read_csv(data_dir / "movies.csv")
    ratings = pd.read_csv(data_dir / "ratings.csv")
    return movies, ratings


movies, ratings = load_data()
st.title("🎬 Movie Recommendation System")
similar_tab, user_tab, popular_tab = st.tabs(["Similar Movies", "For You", "Popular"])

with similar_tab:
    title = st.selectbox("Choose a movie", movies["title"])
    result = recommend_hybrid(movies, ratings, title)
    st.dataframe(
        result[["title", "genres", "similarity_score", "weighted_rating"]],
        hide_index=True,
    )

with user_tab:
    user_id = st.number_input("User ID", min_value=1, max_value=610, value=1)
    result = recommend_for_user(
        movies, ratings, int(user_id), n_neighbors=50, min_votes=10
    )
    st.dataframe(result[["title", "genres", "predicted_rating"]], hide_index=True)

with popular_tab:
    result = get_top_movies(movies, ratings)
    st.dataframe(result[["title", "genres", "weighted_rating"]], hide_index=True)