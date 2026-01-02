from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def build_content_similarity(movies):
    movies['genres'] = movies['genres'].str.replace('|', ' ')
    tfidf = TfidfVectorizer()
    tfidf_matrix = tfidf.fit_transform(movies['genres'])
    similarity_matrix = cosine_similarity(tfidf_matrix)
    return similarity_matrix

def recommend_by_content(movie_index, similarity_matrix, movies, top_n=5):
    scores = list(enumerate(similarity_matrix[movie_index]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)
    top_movies = scores[1:top_n+1]
    return movies.iloc[[i[0] for i in top_movies]]['title'].tolist()
