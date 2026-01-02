from src.data_loader import load_data
from src.collaborative_filtering import (
    build_user_item_matrix,
    compute_similarity,
    recommend_movies
)
from src.content_based_filtering import build_content_similarity, recommend_by_content

def run_recommender():
    movies, ratings = load_data()

    user_item_matrix = build_user_item_matrix(ratings)
    similarity_matrix = compute_similarity(user_item_matrix)

    print("Collaborative Filtering Recommendation:")
    movie_id = user_item_matrix.columns[0]
    print(recommend_movies(movie_id, user_item_matrix, similarity_matrix))

    print("\nContent-Based Recommendation:")
    content_similarity = build_content_similarity(movies)
    print(recommend_by_content(0, content_similarity, movies))
