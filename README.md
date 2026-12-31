# Movie Recommendation System

A project that recommends movies based on genres and user ratings,
built with Python, pandas, scikit-learn, and Streamlit.

## Features

- Popularity: ranks movies by weighted rating
- Content-based: finds movies with similar genres
- Hybrid: blends collaborative and popularity scores; breaks genre-similarity ties by rating
- Collaborative filtering: recommends from similar users' ratings

## Results

60/20/20 random split per user, 100 sampled users, relevant = rating >= 4.
CF settings (50 neighbors, min 10 votes) were chosen on the validation split.

| Model | Precision@10 | Recall@10 |
|---|---|---|
| Popularity | 0.094 | 0.074 |
| User-based CF | 0.110 | 0.119 |
| Hybrid (alpha = 0.5) | 0.122 | 0.129 |

## Limitations

- Results come from a single random split, not a temporal one.
- Content similarity uses genres only.

## Setup

1. Download [MovieLens Latest Small](https://grouplens.org/datasets/movielens/latest/).
2. Put the CSV files in data/raw/movielens/.
3. Run:

bash
python -m venv .venv
source .venv/Scripts/activate  # macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app/app.py
## Dataset

MovieLens data is provided by GroupLens (Harper and Konstan, 2015).