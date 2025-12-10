from sentence_transformers import SentenceTransformer

class Embedder:
    _model = None

    @staticmethod
    def load_model():
        if Embedder._model is None:
            print("Loading embedding model...")
            Embedder._model = SentenceTransformer("all-MiniLM-L6-v2")
        return Embedder._model

    @staticmethod
    def embed(text):
        model = Embedder.load_model()
        return model.encode(text)
    
# Time taken : 8 - 20 min
