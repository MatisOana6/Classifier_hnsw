import hnswlib
import numpy as np
from typing import List, Tuple

class HNSWIndex:
    def __init__(self, dim: int, max_elements: int = 10000):
        self.index = hnswlib.Index(space='cosine', dim=dim)
        self.index.init_index(max_elements=max_elements, ef_construction=200, M=16)
        self.index.set_ef(50)

    def add_items(self, vectors: np.ndarray, labels: List[str]):
        self.index.add_items(vectors, np.arange(len(labels)))
        self.labels = labels

    def query(self, vectors: np.ndarray, k: int = 5) -> Tuple[np.ndarray, List[List[str]]]:
        distances, indices = self.index.knn_query(vectors, k=k)
        label_results = [[self.labels[i] for i in row] for row in indices]
        return distances, label_results
