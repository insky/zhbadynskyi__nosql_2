# scripts/06_hybrid_search.py
import os
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

load_dotenv()

INDEX_NAME = "arxiv-papers"
MODEL_NAME = "allenai/specter2_base"
TOP_K = 10   # беремо ширше, щоб RRF міг переранжувати

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index = pc.Index(INDEX_NAME)
model = SentenceTransformer(MODEL_NAME)
df = pd.read_parquet("data/arxiv_subset.parquet").reset_index(drop=True)

# Побудова BM25 індексу
def build_bm25_index(df):
    tokenized_corpus = [doc.split() for doc in (df["title"] + " " + df["abstract"])]
    return BM25Okapi(tokenized_corpus)

# RRF (Reciprocal Rank Fusion) для об’єднання результатів
def reciprocal_rank_fusion(bm25_results, vector_results, k=TOP_K):
    # Створюємо словник для зберігання документів і їх RRF-скорів
    rrf_scores = {}

    # Додаємо BM25 результати
    for rank, doc_id in enumerate(bm25_results[:k]):
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + 1 / (rank + 1)

    # Додаємо векторні результати
    for rank, (doc_id, _, _) in enumerate(vector_results[:k]):
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + 1 / (rank + 1)

    # Сортуємо документи за RRF-скором
    sorted_docs = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)

    return sorted_docs[:k]

# BM25;
def search_bm25(bm25_index, query):
    tokenized_query = query.split()
    return bm25_index.get_top_n(tokenized_query, df.index.tolist(), n=TOP_K)


# векторний (Pinecone);
def search_vector(index, query):
    query_embedding = model.encode(query).tolist()
    results = index.query(vector=query_embedding, top_k=TOP_K, include_metadata=True)
    return [(res["metadata"]["arxiv_id"], res["metadata"]["title"], res["score"]) for res in results["matches"]]

# гібридний (BM25 + векторний через RRF).
def search_hybrid(bm25_index, index, query):
    bm25_results = search_bm25(bm25_index, query)
    vector_results = search_vector(index, query)
    return reciprocal_rank_fusion(bm25_results, vector_results, k=TOP_K)


test_queries = [
    "BERT fine-tuning",
    "Yann LeCun convolutional networks",
    "making computers understand human emotions from text"
]

bm25_index = build_bm25_index(df)
pinecone_index = pc.Index(INDEX_NAME)

for query in test_queries:
    print(f"\nSearch results for query: '{query}' (BM25)")
    bm25_results = search_bm25(bm25_index, query)
    for rank, doc_id in enumerate(bm25_results[:5]):
        print(f"Rank {rank + 1}: Id: {df.loc[doc_id, 'id']}, Title: {df.loc[doc_id, 'title']}")

    print(f"\nSearch results for query: '{query}' (Vector Search)")
    vector_results = search_vector(pinecone_index, query)
    for rank, (doc_id, title, score) in enumerate(vector_results[:5]):
        print(f"Rank {rank + 1}: Id: {doc_id}, Score: {score}, Title: {title}")

    print(f"\nSearch results for query: '{query}' (Hybrid Search with RRF)")
    hybrid_results = search_hybrid(bm25_index, pinecone_index, query)
    for rank, (doc_id, rrf_score) in enumerate(hybrid_results[:5]):
        if isinstance(doc_id, int):
            arxiv_id = df.loc[doc_id, 'id']
            title = df.loc[doc_id, 'title']
        else:
            arxiv_id = doc_id
            title = df[df['id'] == doc_id]['title'].values[0]
        print(f"Rank {rank + 1}: Id: {arxiv_id}, RRF Score: {rrf_score}, Title: {title}")
