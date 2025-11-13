import numpy as np
import pandas as pd
import torch

from preprocessing import Preprocessor
from embedding_generator import EmbeddingGenerator
from hnsw_index import HNSWIndex
from cross_encoder import CrossEncoderReranker
from label_selector import LabelSelector
from gpt_refiner import GPTRefiner

class CompanyClassifierPipeline:
    def __init__(self, use_cross_encoder=True, use_gpt=False):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.pre = Preprocessor()
        self.embedder = EmbeddingGenerator(device=self.device)
        self.selector = LabelSelector()
        self.use_cross_encoder = use_cross_encoder
        self.use_gpt = use_gpt

        if self.use_cross_encoder:
            self.reranker = CrossEncoderReranker(device=self.device)
        else:
            self.reranker = None

        if self.use_gpt:
            self.gpt = GPTRefiner()
        else:
            self.gpt = None

    def run(self, df_companies: pd.DataFrame, df_taxonomy: pd.DataFrame, text_fields=["description"], top_k=5):
        #  Preprocess
        company_texts = self.pre.prepare_texts(df_companies, text_fields)
        label_texts = [self.pre.clean_text(str(l)) for l in df_taxonomy["label"].tolist()]

        #  Embeddings
        company_vecs = self.embedder.encode(company_texts).cpu().numpy().astype("float32")
        label_vecs = self.embedder.encode(label_texts).cpu().numpy().astype("float32")

        #  HNSW search
        index = HNSWIndex(dim=label_vecs.shape[1], max_elements=len(label_vecs)*2)
        index.add_items(label_vecs, label_texts)
        distances, candidate_labels = index.query(company_vecs, k=top_k)

        #  Optional cross-encoder reranking
        if self.use_cross_encoder:
            rerank_scores = self.reranker.score_pairs(company_texts, candidate_labels)
        else:
            # Use cosine similarity from HNSW as scores
            rerank_scores = (1 - distances).tolist()

        #  Adaptive selection
        selected_labels = self.selector.select(rerank_scores, candidate_labels)

        #  Optional GPT refinement
        if self.use_gpt and self.gpt is not None:
            refined = []
            for text, labels in zip(company_texts, selected_labels):
                refined_labels = self.gpt.refine(text, labels)
                refined.append(refined_labels if refined_labels else labels)
            selected_labels = refined

        #  Save results
        df_companies["predicted_labels"] = ["; ".join(l) for l in selected_labels]
        return df_companies
