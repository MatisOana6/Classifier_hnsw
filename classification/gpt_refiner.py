from transformers import pipeline
from typing import List

class GPTRefiner:
    def __init__(self, model="google/flan-t5-large"):
        self.pipe = pipeline("text2text-generation", model=model)

    def refine(self, description: str, candidates: List[str]) -> List[str]:
        if not candidates:
            return []
        prompt = f"""
You are an expert in insurance taxonomy.
Company description: "{description}"
Candidate labels: {', '.join(candidates)}
Return only the correct ones, comma separated, or 'none'.
"""
        out = self.pipe(prompt, max_new_tokens=60)[0]['generated_text']
        return [l for l in candidates if l.lower() in out.lower()]
