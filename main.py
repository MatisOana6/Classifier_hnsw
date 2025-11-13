import pandas as pd
from pipeline import CompanyClassifierPipeline
from embedding_generator import EmbeddingGenerator
from validation import PipelineValidator

def main():
    companies_path = "data/ml_insurance_challenge.csv"
    taxonomy_path = "data/insurance_taxonomy - insurance_taxonomy.csv"

    df_companies = pd.read_csv(companies_path)
    df_taxonomy = pd.read_csv(taxonomy_path)

    # Run main pipeline
    pipeline = CompanyClassifierPipeline(use_cross_encoder=True, use_gpt=False)
    df_result = pipeline.run(df_companies, df_taxonomy, text_fields=["description"], top_k=5)

    # Validation
    embedder = EmbeddingGenerator()
    embeddings = embedder.encode(df_result["description"].tolist()).cpu().numpy().astype("float32")

    # Example: agreement between HNSW + CrossEncoder
    candidate_labels_list = [
        df_result["predicted_labels"].str.split("; ").tolist(),  # HNSW + selection
        # Here you could add alternative predictions, e.g., zero-shot GPT, TF-IDF, Naive Bayes
    ]

    validator = PipelineValidator()
    df_validated = validator.validate(df_result, embeddings, candidate_labels_list)

    df_validated.to_csv("data/classified_companies_validated.csv", index=False)
    print("Classification and validation completed!")

if __name__ == "__main__":
    main()
