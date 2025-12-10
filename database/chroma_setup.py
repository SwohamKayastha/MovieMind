# import chromadb
# from chromadb.config import Settings

# def get_chroma_collection():
#     client = chromadb.Client(Settings(chroma_db_impl="duckdb+parquet",
#                                       persist_directory="./chroma_db"))
#     collection = client.get_or_create_collection(name="movies")
#     return collection

# database/chroma_setup.py

from chromadb import PersistentClient

def get_chroma_collection():
    client = PersistentClient(path="./chroma_db")

    # Get or create the collection
    collection = client.get_or_create_collection(
        name="movies",
        metadata={"hnsw:space": "cosine"}  # use cosine similarity
    )
    return collection
