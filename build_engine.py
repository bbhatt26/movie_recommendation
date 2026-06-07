import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pickle

print(" Downloading 2,000 movies from the internet... please wait.")
url = "https://raw.githubusercontent.com/rengalv/Movies-Data-Analysis-Grab-a-Popcorn/master/tmdb_5000_movies.csv"

try:
    # 1. Fetch and clean the data
    movies = pd.read_csv(url)
    movies = movies[['id', 'original_title', 'overview']]
    movies.rename(columns={'id': 'movie_id', 'original_title': 'title'}, inplace=True)
    movies.dropna(inplace=True)
    
    # 2. Limit to 2,000 movies to ensure it runs smoothly on your machine
    movies = movies.head(2000).reset_index(drop=True)

    print(" Training the Machine Learning Model (TF-IDF & Cosine Similarity)...")
    tfidf = TfidfVectorizer(max_features=5000, stop_words='english')
    vectors = tfidf.fit_transform(movies['overview']).toarray()
    similarity = cosine_similarity(vectors)

    print(" Saving the model files...")
    pickle.dump(movies.to_dict(), open('movies_dict.pkl', 'wb'))
    pickle.dump(similarity, open('similarity.pkl', 'wb'))

    print(" Success! The engine is built. You can now run the Streamlit app.")

except Exception as e:
    print(f" Error downloading data. Please check your internet connection. Details: {e}")