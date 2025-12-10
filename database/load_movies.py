# import pandas as pd
# import ast
# from embeddings.embedder import Embedder
# from database.chroma_setup import get_chroma_collection

# def load_movies_to_chroma():
#     print("Loading movie dataset...")

#     movies = pd.read_csv("data/movies_metadata.csv", low_memory=False)

#     movies = movies[['id', 'title', 'overview', 'genres']]
#     movies = movies.dropna(subset=['overview'])

#     def parse_genres(g):
#         try:
#             lst = ast.literal_eval(g)
#             return ", ".join([item['name'] for item in lst])
#         except:
#             return ""

#     movies['genres'] = movies['genres'].apply(parse_genres)

#     movies['combined'] = (
#         movies['title'] + " | Genres: " + movies['genres'] +
#         " | Overview: " + movies['overview']
#     )

#     collection = get_chroma_collection()

#     print("Embedding movies...")
#     embedder = Embedder.load_model()

#     for idx, row in movies.iterrows():
#         vector = embedder.encode(row['combined']).tolist()
#         collection.upsert(
#             ids=[str(row['id'])],
#             embeddings=[vector],
#             metadatas=[{
#                 "title": row['title'],
#                 "genres": row['genres'],
#                 "overview": row['overview']
#             }]
#         )

#     print("Movies loaded into ChromaDB!")
    

# database/load_movies.py
import pandas as pd
import ast
import os
from embeddings.embedder import Embedder
from database.chroma_setup import get_chroma_collection

def load_movies_to_chroma(force_reload=False):
    print("Loading movie dataset...")

    collection = get_chroma_collection()

    # If not forcing reload, skip if collection already has data
    try:
        count = collection.count()
    except Exception:
        # fallback: if count() not available, check persist dir
        count = None

    if not force_reload and count and count > 0:
        print(f"Chroma collection already initialized with {count} items. Skipping load.")
        return

    movies = pd.read_csv("data/movies_metadata.csv", low_memory=False)
    movies = movies[['id', 'title', 'overview', 'genres']].dropna(subset=['overview'])

    def parse_genres(g):
        try:
            lst = ast.literal_eval(g)
            return ", ".join([item.get('name','') for item in lst])
        except Exception:
            return ""

    movies['genres'] = movies['genres'].apply(parse_genres)
    movies['combined'] = (
        movies['title'].fillna('') + " | Genres: " + movies['genres'].fillna('') +
        " | Overview: " + movies['overview'].fillna('')
    )

    print("Embedding movies in batches...")
    model = Embedder.load_model()

    # upsert in batches for speed (and to avoid memory explosion)
    batch_size = 256
    ids, embeddings, metadatas = [], [], []
    for i, row in movies.iterrows():
        ids.append(str(row['id']))
        embeddings.append(model.encode(row['combined']).tolist())
        metadatas.append({
            "title": row['title'],
            "genres": row['genres'],
            "overview": row['overview']
        })

        if len(ids) >= batch_size:
            collection.upsert(ids=ids, embeddings=embeddings, metadatas=metadatas)
            ids, embeddings, metadatas = [], [], []

    # final batch
    if ids:
        collection.upsert(ids=ids, embeddings=embeddings, metadatas=metadatas)

    print("Movies loaded into ChromaDB!")
