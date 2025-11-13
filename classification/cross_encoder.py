from transformers import AutoTokenizer, AutoModelForSequenceClassification
from typing import List
import torch

class CrossEncoderReranker:
    def __init__(self, model_name="cross-encoder/ms-marco-MiniLM-L6-v3", device=None):
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(self.device)

    def score_pairs(self, texts: List[str], candidate_labels: List[List[str]]) -> List[List[float]]:
        all_scores = []
        for text, labels in zip(texts, candidate_labels):
            scores = []
            for label in labels:
                inputs = self.tokenizer(text, label, return_tensors="pt", truncation=True, padding=True).to(self.device)
                with torch.no_grad():
                    logits = self.model(**inputs).logits
                    scores.append(torch.sigmoid(logits).item())
            all_scores.append(scores)
        return all_scores
