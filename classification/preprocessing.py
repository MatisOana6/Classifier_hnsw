import re
import pandas as pd
from typing import List

class Preprocessor:
    def __init__(self, lowercase=True, remove_stopwords=False):
        self.lowercase = lowercase
        self.remove_stopwords = remove_stopwords
        if remove_stopwords:
            from nltk.corpus import stopwords
            self.stopwords = set(stopwords.words('english'))

    def clean_text(self, text: str) -> str:
        if not isinstance(text, str):
            return ""
        if self.lowercase:
            text = text.lower()
        text = re.sub(r'[^a-z0-9\s.,-]', ' ', text)
        if self.remove_stopwords:
            text = " ".join([w for w in text.split() if w not in self.stopwords])
        return re.sub(r'\s+', ' ', text).strip()

    def prepare_texts(self, df: pd.DataFrame, text_fields: List[str]) -> List[str]:
        combined = []
        for _, row in df.iterrows():
            joined = " | ".join(str(row[f]) for f in text_fields if f in row)
            combined.append(self.clean_text(joined))
        return combined
