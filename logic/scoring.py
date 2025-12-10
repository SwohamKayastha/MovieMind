from embeddings.embedder import Embedder
from database.chroma_setup import get_chroma_collection

def get_recommendations(answers, top_n=10):
    user_profile_text = " ".join(answers)

    user_vector = Embedder.embed(user_profile_text)

    collection = get_chroma_collection()

    results = collection.query(
        query_embeddings=[user_vector.tolist()],
        n_results=top_n
    )

    movies = []
    for metadata in results['metadatas'][0]:
        movies.append(metadata)

    return movies
