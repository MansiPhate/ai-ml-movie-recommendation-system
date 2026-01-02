import sys
import os

# Make src importable
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st
import pandas as pd

from src.posters import get_movie_poster
from src.data_loader import load_data
from src.collaborative_filtering import (
    build_user_item_matrix,
    compute_similarity,
    recommend_movies
)
from src.content_based_filtering import (
    build_content_similarity,
    recommend_by_content
)

# Page config
st.set_page_config(
    page_title="AI Movie Recommendation System",
    page_icon="🎬",
    layout="centered"
)

# CSS for aligned grid cards
st.markdown("""
<style>
.movie-card {
    height: 380px;                 /* reduce extra space */
    display: flex;
    flex-direction: column;
    justify-content: flex-start;   /* stop pushing title down */
    align-items: center;
    text-align: center;
}

.movie-poster img {
    height: 300px;
    width: 100%;
    object-fit: cover;
    border-radius: 10px;
}

.movie-title {
    font-size: 0.9rem;
    font-weight: 500;
    color: #ffffff;               /* ensure visibility */
    margin-top: 6px;              /* bring title closer */
    line-height: 1.2;
}
</style>
""", unsafe_allow_html=True)

st.title("🎬 AI Movie Recommendation System")
st.caption("Personalized recommendations using Machine Learning")

# Debug (remove before final deploy)
st.write("TMDB key loaded:", bool(st.secrets.get("TMDB_API_KEY")))

# Load data
movies, ratings = load_data()

# Precompute models
user_item_matrix = build_user_item_matrix(ratings)
collab_similarity = compute_similarity(user_item_matrix)
content_similarity = build_content_similarity(movies)

# Movie selection
movie_titles = movies['title'].tolist()
selected_movie = st.selectbox("Choose a movie you like 👇", movie_titles)

movie_index = movies[movies['title'] == selected_movie].index[0]
movie_id = movies[movies['title'] == selected_movie]['movieId'].values[0]

# Rating slider
user_rating = st.slider(
    "How much do you like this movie? ⭐",
    min_value=1.0,
    max_value=5.0,
    value=4.0,
    step=0.5
)

st.caption(f"Using your rating: {user_rating} ⭐ to personalize recommendations")

# Button
if st.button("✨ Recommend Movies"):

    # -------- Collaborative Filtering --------
    st.subheader("🤝 Collaborative Filtering")

    collab_recs = recommend_movies(
        movie_id,
        user_item_matrix,
        collab_similarity
    )

    cols = st.columns(3)
    for i, mid in enumerate(collab_recs):
        title = movies[movies['movieId'] == mid]['title'].values[0]
        poster = get_movie_poster(title)

        with cols[i % 3]:
            st.markdown(
                f"""
                <div class="movie-card">
                    <div class="movie-poster">
                        <img src="{poster}" />
                    </div>
                    <div class="movie-title">{title}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

    # -------- Content-Based Filtering --------
    st.subheader("🧠 Content-Based Filtering")

    content_recs = recommend_by_content(
        movie_index,
        content_similarity,
        movies
    )

    cols = st.columns(3)
    for i, title in enumerate(content_recs):
        poster = get_movie_poster(title)

        with cols[i % 3]:
            st.markdown(
                f"""
                <div class="movie-card">
                    <div class="movie-poster">
                        <img src="{poster}" />
                    </div>
                    <div class="movie-title">{title}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

    # -------- Recommendations --------
    st.subheader("🎉 Recommendations")

    cols = st.columns(3)
    for i, title in enumerate(content_recs):
        poster = get_movie_poster(title)

        with cols[i % 3]:
            st.markdown(
                f"""
                <div class="movie-card">
                    <div class="movie-poster">
                        <img src="{poster}" />
                    </div>
                    <div class="movie-title">{title}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

    for i, mid in enumerate(collab_recs):
        title = movies[movies['movieId'] == mid]['title'].values[0]
        poster = get_movie_poster(title)

        with cols[i % 3]:
            st.markdown(
                f"""
                <div class="movie-card">
                    <div class="movie-poster">
                        <img src="{poster}" />
                    </div>
                    <div class="movie-title">{title}</div>
                </div>
                """,
                unsafe_allow_html=True
            )