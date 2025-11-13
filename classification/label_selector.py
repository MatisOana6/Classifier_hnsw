from typing import List
import numpy as np

class LabelSelector:
    def __init__(self, method="adaptive"):
        self.method = method

    def select(self, scores: List[List[float]], labels: List[List[str]]) -> List[List[str]]:
        final = []
        for sc, lab in zip(scores, labels):
            if not sc:
                final.append([])
                continue
            arr = np.array(sc)
            if self.method == "adaptive":
                threshold = np.mean(arr) + 0.3 * np.std(arr)
            else:
                threshold = 0.5
            selected = [l for l, s in zip(lab, sc) if s >= threshold]
            final.append(selected)
        return final
