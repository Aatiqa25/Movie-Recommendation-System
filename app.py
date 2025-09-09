import streamlit as st
import pandas as pd
import numpy as np
import requests
import pickle
import os
from io import StringIO
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse.linalg import svds

st.set_page_config(page_title="Movie Recommendation System", layout="wide")

TMDB_API_KEY = "810b2ba1024577ad815387dd0a655958"
TMDB_BASE_URL = "https://api.themoviedb.org/3"
TMDB_IMAGE_BASE_URL = "https://image.tmdb.org/t/p/w500"

class TMDBClient:
    def __init__(self, api_key):
        self.api_key = api_key
        self.base_url = TMDB_BASE_URL
        self.image_base_url = TMDB_IMAGE_BASE_URL
        
    def search_movie(self, title, year=None):
        url = f"{self.base_url}/search/movie"
        params = {'api_key': self.api_key, 'query': title}
        if year:
            params['year'] = year
            
        try:
            response = requests.get(url, params=params)
            response.raise_for_status()
            data = response.json()
            if data['results']:
                return data['results'][0]
            return None
        except:
            return None
    
    def get_poster_url(self, poster_path):
        if poster_path:
            return f"{self.image_base_url}{poster_path}"
        return None

class UserBasedCF:
    def __init__(self, user_item_matrix):
        self.user_item_matrix = user_item_matrix
        self.user_similarity = None
        
    def compute_user_similarity(self):
        matrix = self.user_item_matrix.values
        self.user_similarity = cosine_similarity(matrix)
        self.user_similarity = pd.DataFrame(
            self.user_similarity,
            index=self.user_item_matrix.index,
            columns=self.user_item_matrix.index
        )
        return self.user_similarity
    
    def get_user_recommendations(self, user_id, n_recommendations=10, min_similarity=0.1):
        if self.user_similarity is None:
            self.compute_user_similarity()
            
        user_ratings = self.user_item_matrix.loc[user_id]
        similar_users = self.user_similarity.loc[user_id].sort_values(ascending=False)
        similar_users = similar_users[similar_users >= min_similarity]
        similar_users = similar_users[similar_users.index != user_id]
        
        unrated_movies = user_ratings[user_ratings == 0].index
        recommendations = {}
        
        for movie_id in unrated_movies:
            similar_user_ratings = []
            similarity_scores = []
            
            for similar_user_id in similar_users.head(50).index:
                rating = self.user_item_matrix.loc[similar_user_id, movie_id]
                if rating > 0:
                    similar_user_ratings.append(rating)
                    similarity_scores.append(similar_users[similar_user_id])
            
            if similar_user_ratings:
                predicted_rating = np.average(similar_user_ratings, weights=similarity_scores)
                recommendations[movie_id] = predicted_rating
        
        recommendations = sorted(recommendations.items(), key=lambda x: x[1], reverse=True)
        return recommendations[:n_recommendations]

class ItemBasedCF:
    def __init__(self, user_item_matrix):
        self.user_item_matrix = user_item_matrix
        self.item_similarity = None
        
    def compute_item_similarity(self):
        matrix = self.user_item_matrix.T.values
        self.item_similarity = cosine_similarity(matrix)
        self.item_similarity = pd.DataFrame(
            self.item_similarity,
            index=self.user_item_matrix.columns,
            columns=self.user_item_matrix.columns
        )
        return self.item_similarity
    
    def get_user_recommendations(self, user_id, n_recommendations=10):
        if self.item_similarity is None:
            self.compute_item_similarity()
            
        user_ratings = self.user_item_matrix.loc[user_id]
        rated_items = user_ratings[user_ratings > 0]
        unrated_items = user_ratings[user_ratings == 0].index
        
        recommendations = {}
        
        for item_id in unrated_items:
            similar_items = self.item_similarity.loc[item_id]
            rated_similar_items = similar_items[rated_items.index]
            
            if len(rated_similar_items) > 0:
                predicted_rating = np.average(
                    rated_items[rated_similar_items.index], 
                    weights=rated_similar_items.values
                )
                recommendations[item_id] = predicted_rating
        
        recommendations = sorted(recommendations.items(), key=lambda x: x[1], reverse=True)
        return recommendations[:n_recommendations]

class SVDRecommender:
    def __init__(self, user_item_matrix, n_factors=50):
        self.user_item_matrix = user_item_matrix
        self.n_factors = n_factors
        self.user_predicted = None
        
    def fit(self):
        user_ratings_mean = np.mean(self.user_item_matrix.values, axis=1)
        ratings_demeaned = self.user_item_matrix.values - user_ratings_mean.reshape(-1, 1)
        
        U, sigma, Vt = svds(ratings_demeaned, k=self.n_factors)
        sigma = np.diag(sigma)
        
        self.user_predicted = np.dot(np.dot(U, sigma), Vt) + user_ratings_mean.reshape(-1, 1)
        
    def get_user_recommendations(self, user_id, n_recommendations=10):
        if self.user_predicted is None:
            self.fit()
        
        user_idx = self.user_item_matrix.index.get_loc(user_id)
        user_ratings = self.user_item_matrix.loc[user_id]
        user_predictions = self.user_predicted[user_idx]
        
        unrated_items = user_ratings[user_ratings == 0].index
        predictions = {}
        
        for movie_id in unrated_items:
            movie_idx = self.user_item_matrix.columns.get_loc(movie_id)
            predictions[movie_id] = user_predictions[movie_idx]
        
        recommendations = sorted(predictions.items(), key=lambda x: x[1], reverse=True)
        return recommendations[:n_recommendations]

@st.cache_data
def load_movielens_data():
    try:
        ratings = pd.read_csv('data/u.data', sep='\t', names=['user_id', 'movie_id', 'rating', 'timestamp'])
        
        movies_columns = ['movie_id', 'title', 'release_date', 'video_release_date', 'imdb_url'] + [f'genre_{i}' for i in range(19)]
        movies = pd.read_csv('data/u.item', sep='|', names=movies_columns, encoding='latin-1')
        
        return ratings, movies
    except Exception as e:
        st.error(f"Error loading dataset: {e}")
        return None, None

@st.cache_data
def create_user_item_matrix(ratings_df):
    return ratings_df.pivot_table(index='user_id', columns='movie_id', values='rating', fill_value=0)

def clean_movie_title(title):
    import re
    return re.sub(r'\s*\(\d{4}\)', '', title).strip()

def extract_movie_year(title):
    import re
    match = re.search(r'\((\d{4})\)', title)
    return int(match.group(1)) if match else None

def main():
    st.markdown("""
    <style>
    .main-banner {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 10px;
        margin-bottom: 2rem;
        text-align: center;
        color: white;
    }
    .creator-banner {
        position: fixed;
        bottom: 20px;
        right: 20px;
        background: linear-gradient(45deg, #667eea, #764ba2, #f093fb, #f5576c);
        background-size: 300% 300%;
        color: white;
        padding: 12px 20px;
        border-radius: 25px;
        font-size: 13px;
        font-weight: 600;
        z-index: 1000;
        box-shadow: 0 8px 25px rgba(0, 0, 0, 0.2);
        animation: gradientShift 3s ease infinite, float 6s ease-in-out infinite;
        cursor: pointer;
        transition: transform 0.3s ease, box-shadow 0.3s ease;
        border: 2px solid rgba(255, 255, 255, 0.3);
        backdrop-filter: blur(10px);
    }
    
    .creator-banner:hover {
        transform: translateY(-5px) scale(1.05);
        box-shadow: 0 15px 35px rgba(0, 0, 0, 0.3);
    }
    
    @keyframes gradientShift {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    
    @keyframes float {
        0%, 100% { transform: translateY(0px); }
        50% { transform: translateY(-10px); }
    }
    .movie-card {
        border: 1px solid #ddd;
        border-radius: 10px;
        padding: 1rem;
        margin: 0.5rem;
        text-align: center;
        background: white;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    </style>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="main-banner">
        <h1>Movie Recommendation System</h1>
        <p>Advanced collaborative filtering and matrix factorization for personalized movie recommendations</p>
        <br>
        <p><strong>Elevvo Pathways</strong></p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="creator-banner">
        Created by Aatiqa Sadiq
    </div>
    """, unsafe_allow_html=True)
    
    ratings_df, movies_df = load_movielens_data()
    
    if ratings_df is None:
        st.error("Failed to load MovieLens dataset. Please check your internet connection.")
        return
    
    user_item_matrix = create_user_item_matrix(ratings_df)
    tmdb_client = TMDBClient(TMDB_API_KEY)
    
    st.sidebar.header("Settings")
    algorithm = st.sidebar.selectbox("Select Algorithm", ["User-Based CF", "Item-Based CF", "SVD"])
    user_id = st.sidebar.selectbox("Select User ID", sorted(ratings_df['user_id'].unique()))
    n_recommendations = st.sidebar.slider("Number of Recommendations", 5, 20, 10)
    
    if st.sidebar.button("Get Recommendations"):
        with st.spinner("Computing recommendations..."):
            if algorithm == "User-Based CF":
                recommender = UserBasedCF(user_item_matrix)
            elif algorithm == "Item-Based CF":
                recommender = ItemBasedCF(user_item_matrix)
            else:
                recommender = SVDRecommender(user_item_matrix)
            
            recommendations = recommender.get_user_recommendations(user_id, n_recommendations)
            
            st.subheader(f"{algorithm} Recommendations for User {user_id}")
            
            cols = st.columns(5)
            for i, (movie_id, predicted_rating) in enumerate(recommendations):
                movie_info = movies_df[movies_df['movie_id'] == movie_id].iloc[0]
                
                with cols[i % 5]:
                    st.markdown(f"""
                    <div class="movie-card">
                        <h4>{movie_info['title'][:30]}</h4>
                        <p><strong>Predicted Rating:</strong> {predicted_rating:.2f}</p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    title = clean_movie_title(movie_info['title'])
                    year = extract_movie_year(movie_info['title'])
                    tmdb_result = tmdb_client.search_movie(title, year)
                    
                    if tmdb_result and tmdb_result.get('poster_path'):
                        poster_url = tmdb_client.get_poster_url(tmdb_result['poster_path'])
                        st.image(poster_url, width=150)
                    else:
                        st.write("No poster available")
    
    st.subheader("Dataset Statistics")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Users", ratings_df['user_id'].nunique())
    with col2:
        st.metric("Total Movies", ratings_df['movie_id'].nunique())
    with col3:
        st.metric("Total Ratings", len(ratings_df))
    with col4:
        st.metric("Average Rating", f"{ratings_df['rating'].mean():.2f}")
    
    st.subheader("How It Works")
    
    tab1, tab2, tab3 = st.tabs(["User-Based CF", "Item-Based CF", "SVD"])
    
    with tab1:
        st.write("User-based collaborative filtering finds users with similar preferences and recommends movies they liked.")
        
    with tab2:
        st.write("Item-based collaborative filtering recommends movies similar to ones the user has already rated highly.")
        
    with tab3:
        st.write("Matrix factorization using SVD decomposes the user-item matrix to find latent factors for recommendations.")

if __name__ == "__main__":
    main()
