import streamlit as st
import pickle
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

st.set_page_config(page_title="Movie Recommender", layout="wide")

# --- ADVANCED NETWORK SETUP ---
# Creates a persistent connection pool and automatically retries failed requests
session = requests.Session()
retries = Retry(total=3, backoff_factor=0.5, status_forcelist=[429, 500, 502, 503, 504])
session.mount('https://', HTTPAdapter(max_retries=retries))
api_key =   "c19426dbaa1bdbe49532ce3c7edd5b5f" 

# with st.sidebar:
#     st.header(" Settings")
#     st.write("To fetch movie posters, enter your TMDB API Key below.")
#     api_key =   "c19426dbaa1bdbe49532ce3c7edd5b5f"   #st.text_input("TMDB API Key:", type="password")
#     st.markdown("Don't have one? Get it for free at [TMDB](https://www.themoviedb.org/).")
#     st.divider()


def fetch_poster(movie_id):
    if not api_key:
        return "https://placehold.co/500x750/1f2022/white/png?text=Enter+API+Key"
        
    url = f"https://api.themoviedb.org/3/movie/{movie_id}?api_key={api_key}&language=en-US"
    
    try:
        # Changed 'requests.get' to 'session.get' to use our high-speed tunnel
        response = session.get(url, timeout=15)
        
        if response.status_code == 200:
            data = response.json()
            poster_path = data.get('poster_path')
            if poster_path:
                return "https://image.tmdb.org/t/p/w500/" + poster_path
            else:
                return "https://placehold.co/500x750/1f2022/white/png?text=No+Poster+Found"
        elif response.status_code == 401:
            return "https://placehold.co/500x750/1f2022/white/png?text=Invalid+API+Key"
        else:
            return f"https://placehold.co/500x750/1f2022/white/png?text=API+Error+{response.status_code}"
            
    except requests.exceptions.RequestException as e:
        return "https://placehold.co/500x750/1f2022/white/png?text=Connection+Timeout"
    
# --- LOAD DATA ---
try:
    movies_dict = pickle.load(open('movies_dict.pkl', 'rb'))
    movies = pd.DataFrame(movies_dict)
    similarity = pickle.load(open('similarity.pkl', 'rb'))
except FileNotFoundError:
    st.error(" Model files not found! Please run `python build_engine.py` first.")
    st.stop()

# --- RECOMMENDATION LOGIC ---
def recommend(movie):
    movie_index = movies[movies['title'] == movie].index[0]
    distances = similarity[movie_index]
    # Get top 5 recommendations
    movies_list = sorted(list(enumerate(distances)), reverse=True, key=lambda x: x[1])[1:6]
    
    recommended_movies = []
    recommended_movies_posters = []
    
    for i in movies_list:
        movie_id = movies.iloc[i[0]].movie_id
        recommended_movies.append(movies.iloc[i[0]].title)
        recommended_movies_posters.append(fetch_poster(movie_id))
        
    return recommended_movies, recommended_movies_posters

# --- MAIN UI ---
st.title(' AI Movie Recommender System')

selected_movie_name = st.selectbox(
    'Search our database of 2,000 movies:',
    movies['title'].values
)

if st.button('Recommend'):
    with st.spinner('Calculating recommendations and fetching posters...'):
        names, posters = recommend(selected_movie_name)
        
        # Dynamically create columns based on exact number of results
        cols = st.columns(len(names))
        
        for idx, col in enumerate(cols):
            with col:
                st.image(posters[idx], use_container_width=True)
                st.markdown(f"**{names[idx]}**")