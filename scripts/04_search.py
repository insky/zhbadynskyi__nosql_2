# scripts/04_search.py
import os
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer
from datetime import datetime

load_dotenv()

INDEX_NAME = "arxiv-papers"
MODEL_NAME = "allenai/specter2_base"
TOP_K = 5

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index = pc.Index(INDEX_NAME)
model = SentenceTransformer(MODEL_NAME)
df = pd.read_parquet("data/arxiv_subset.parquet")

# функція кодування запиту в ембеддинг
def encode_query(query):
    return model.encode(query).tolist()

# функція пошуку з можливістю фільтрації
def search(query, top_k=TOP_K, filter=None):
    query_embedding = encode_query(query)
    results = index.query(
        vector=query_embedding,
        top_k=top_k,
        include_metadata=True,
        filter=filter
    )
    return results

# функція для виведення результатів
def print_results(results):
    if not results["matches"]:
        print("No matches found.")
        return

    for match in results["matches"]:
        id = match["metadata"]["arxiv_id"]
        title = match["metadata"]["title"]
        category = match["metadata"]["category"]
        year = match["metadata"]["year"]
        abstract = match["metadata"]["abstract"]
        score = match["score"]
        print(f"Id: {id}\nTitle: {title}\nCategory: {category}\nYear: {year}\nAbstract: {abstract}...\nScore: {score}\n{'-'*80}")

# функція для обчислення метрик схожості на локальних ембеддингах:
def embedding_metric(query_embedding, doc_embedding, metric="cosine", top_k=TOP_K):
    query_embedding = np.asarray(query_embedding)
    doc_embedding = np.asarray(doc_embedding)

    if metric == "cosine":
        query_norm = np.linalg.norm(query_embedding)
        doc_norms = np.linalg.norm(doc_embedding, axis=1)
        scores = (doc_embedding @ query_embedding) / (doc_norms * query_norm)
        scores = np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)
        ascending = False
        score_label = "cosine_similarity"
    elif metric == "dot_product":
        scores = doc_embedding @ query_embedding
        ascending = False
        score_label = "dot_product"
    elif metric == "l2_distance":
        scores = np.linalg.norm(doc_embedding - query_embedding, axis=1)
        ascending = True
        score_label = "l2_distance"
    else:
        raise ValueError("Unsupported metric")

    ranking = df.loc[:, ["id", "title"]].copy()
    ranking[score_label] = scores
    ranking = ranking.sort_values(score_label, ascending=ascending).head(top_k)

    print(f"\nTop-{top_k} by {metric}:")
    for _, row in ranking.iterrows():
        print(
            f"Id: {row['id']}\nTitle: {row['title']}\n"
            f"{score_label}: {row[score_label]}\n{'-' * 80}"
        )


query = "teaching machines to recognize objects in pictures"

# чистий семантичний пошук
results = search(query)
print_results(results)


# пошук з фільтрацією
# приклад A: статті по reinforcement learning за останні 5 років і категорія cs.LG
from_year = datetime.now().year - 5
filter_a = {
    "$and": [
        {"category": {"$eq": "cs.LG"}},
        {"year": {"$gte": from_year}}
    ]
}
results_a = search("reinforcement learning", filter=filter_a)
print("\nResults for filter A:")
print_results(results_a)


# приклад B: більш старі статті (до 2015 року), будь-яка категорія
filter_b = {
    "year": {"$lt": 2015}
}
results_b = search("machine learning", filter=filter_b)
print("\nResults for filter B:")
print_results(results_b)


# завантаження ембеддингів
embeddings = np.load("embeddings/embeddings.npy")
query_embedding = encode_query(query)

# обчислення метрик
embedding_metric(query_embedding, embeddings, metric="cosine")
embedding_metric(query_embedding, embeddings, metric="dot_product")
embedding_metric(query_embedding, embeddings, metric="l2_distance")

