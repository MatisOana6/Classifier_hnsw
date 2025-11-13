from sentence_transformers import SentenceTransformer
from typing import List
import torch

class EmbeddingGenerator:
    def __init__(self, model_name="intfloat/e5-large-v2", device=None):
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = SentenceTransformer(model_name, device=self.device)

    def encode(self, texts: List[str], batch_size: int = 32):
        return self.model.encode(texts, batch_size=batch_size, convert_to_tensor=True, normalize_embeddings=True)
