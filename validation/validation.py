import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import AgglomerativeClustering
import pandas as pd

class PipelineValidator:
    """
    Validate multi-step classification pipeline without ground truth.
    Measures:
    1. Agreement between methods
    2. Clustering coherence
    3. Flags for manual review
    """

    def __init__(self, similarity_threshold=0.7, review_threshold=0.5):
        self.sim_thresh = similarity_threshold
        self.review_thresh = review_threshold

    def compute_agreement(self, candidate_labels_list):
        """
        candidate_labels_list: list of lists from different methods
        Returns agreement score (0-1)
        """
        n_methods = len(candidate_labels_list)
        agreement_scores = []

        for labels_set in zip(*candidate_labels_list):
            # Count unique labels predicted across methods
            all_labels = [set(l) for l in labels_set]
            if not all_labels:
                agreement_scores.append(0)
                continue
            common = set.intersection(*all_labels)
            union = set.union(*all_labels)
            score = len(common) / max(1, len(union))
            agreement_scores.append(score)
        return np.array(agreement_scores)

    def cluster_labels(self, embeddings, n_clusters=10):
        """
        Cluster companies based on embeddings
        """
        clustering = AgglomerativeClustering(n_clusters=n_clusters, affinity='cosine', linkage='average')
        clusters = clustering.fit_predict(embeddings)
        return clusters

    def needs_review(self, agreement_scores):
        """
        Flag companies where agreement is low
        """
        return agreement_scores < self.review_thresh

    def validate(self, df: pd.DataFrame, embeddings: np.ndarray, candidate_labels_list: list):
        """
        df: DataFrame with companies
        embeddings: np.array of company embeddings
        candidate_labels_list: list of predicted labels from different methods
        """
        agreement = self.compute_agreement(candidate_labels_list)
        clusters = self.cluster_labels(embeddings)
        review_flags = self.needs_review(agreement)

        df = df.copy()
        df['agreement_score'] = agreement
        df['cluster'] = clusters
        df['needs_review'] = review_flags

        return df
