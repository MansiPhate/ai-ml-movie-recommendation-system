import requests
import streamlit as st

IMAGE_BASE_URL = "https://image.tmdb.org/t/p/w500"

@st.cache_data(show_spinner=False)
def get_movie_poster(title):
    api_key = st.secrets.get("TMDB_API_KEY")

    if not api_key:
        return "https://via.placeholder.com/300x450?text=No+Poster"

    clean_title = title.split("(")[0].strip()

    url = "https://api.themoviedb.org/3/search/movie"
    params = {
        "api_key": api_key,
        "query": clean_title
    }

    try:
        response = requests.get(url, params=params, timeout=5)
        response.raise_for_status()
        data = response.json()

        if data.get("results"):
            poster_path = data["results"][0].get("poster_path")
            if poster_path:
                return IMAGE_BASE_URL + poster_path

    except requests.exceptions.RequestException:
        pass

    # Fallback poster (THIS MUST BE INSIDE FUNCTION)
    return "https://upload.wikimedia.org/wikipedia/commons/6/65/No-Image-Placeholder.svg"
