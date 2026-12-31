# Movie Recommendation System

A project that recommends movies based on genres and user ratings,
built with Python, pandas, scikit-learn, and Streamlit.

## Features

- Popularity: ranks movies by weighted rating
- Content-based: finds movies with similar genres
- Hybrid: breaks similarity ties with weighted rating
- Collaborative filtering: recommends from similar users' ratings

## Results

Random 80/20 split per user, 100 sampled users, relevant = rating >= 4.

| Model | Precision@10 | Recall@10 |
|---|---|---|
| Popularity | 0.102 | 0.083 |
| User-based CF | 0.123 | 0.128 |

## Limitations

- CF settings were tuned on the test split, so results are optimistic.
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