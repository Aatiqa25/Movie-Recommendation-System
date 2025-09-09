# Movie Recommendation System

A comprehensive movie recommendation system built using collaborative filtering and matrix factorization techniques.

## Live demo
Try the demo here:

[Open the live demo → Movie Recommendation System Project by Aatiqa](https://movie-recommendation-by-nastenka.streamlit.app/)


## Features

- **User-Based Collaborative Filtering**: Recommends movies based on user similarity
- **Item-Based Collaborative Filtering**: Recommends movies based on item similarity
- **Matrix Factorization (SVD)**: Advanced recommendation using singular value decomposition
- **TMDB Integration**: Fetches movie posters and metadata
- **Performance Evaluation**: Precision@K metrics
- **Interactive Web App**: Clean Streamlit interface

## Dataset

Uses the MovieLens 100K dataset enhanced with TMDB API for movie posters and additional metadata.

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Run the Jupyter notebook:
```bash
jupyter notebook Movie_Recommendation_System.ipynb
```

3. Run the Streamlit app:
```bash
streamlit run app.py
```

## Usage

### Jupyter Notebook
- Open `Movie_Recommendation_System.ipynb`
- Run all cells to train models and see analysis
- Models are automatically saved to `recommendation_models.pkl`

### Streamlit App
- Select recommendation algorithm
- Choose user ID
- Set number of recommendations
- View recommendations with movie posters

## Author

Created by Aatiqa Sadiq for Elevvo Pathways


