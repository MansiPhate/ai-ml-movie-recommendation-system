import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity # type: ignore

def build_user_item_matrix(ratings):
    matrix = ratings.pivot_table(
        index='userId',
        columns='movieId',
        values='rating'
    ).fillna(0)
    return matrix

def compute_similarity(user_item_matrix):
    return cosine_similarity(user_item_matrix.T)

def recommend_movies(movie_id, user_item_matrix, similarity_matrix, top_n=5):
    movie_index = user_item_matrix.columns.get_loc(movie_id)
    similarity_scores = list(enumerate(similarity_matrix[movie_index]))
    similarity_scores = sorted(similarity_scores, key=lambda x: x[1], reverse=True)
    similar_movies = similarity_scores[1:top_n+1]
    return [user_item_matrix.columns[i[0]] for i in similar_movies]