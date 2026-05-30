# scripts/03_load_to_pinecone.py
import os
import numpy as np
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

INPUT_PARQUET = "data/arxiv_subset.parquet"
INPUT_EMBEDDINGS = "embeddings/embeddings.npy"
INDEX_NAME = "arxiv-papers"
VECTOR_DIM = 768
BATCH_SIZE = 200   # Pinecone рекомендує батчі до 200 векторів

# Ініціалізація клієнта
pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])

# Створюємо індекс (якщо не існує)
if INDEX_NAME not in pc.list_indexes().names():
    pc.create_index(
        name=INDEX_NAME,
        dimension=VECTOR_DIM,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )
index = pc.Index(INDEX_NAME)

# Завантажуємо дані
df = pd.read_parquet(INPUT_PARQUET)
embeddings = np.load(INPUT_EMBEDDINGS)

# Підготовка та завантаження даних батчами
for start in tqdm(range(0, len(df), BATCH_SIZE), desc="Завантаження в Pinecone"):
    end = min(start + BATCH_SIZE, len(df))
    batch_df = df.iloc[start:end]
    batch_embeddings = embeddings[start:end]

    vectors = []
    for i, row in batch_df.iterrows():
        vector_id = f"paper_{i}"
        metadata = {
            "arxiv_id": row['id'],
            "title": row['title'],
            "abstract": row['abstract'][:500],  # обмежуємо до 500 символів
            "authors": row['authors'][:200],    # обмежуємо до 200 символів
            "year": row['year'],
            "category": row['category']
        }
        vectors.append((vector_id, batch_embeddings[i - start].tolist(), metadata))

    index.upsert(vectors)

# Виводимо загальну кількість векторів в індексі
index_stats = index.describe_index_stats()
total_vectors = index_stats['total_vector_count']
print(f'Загальна кількість векторів в індексі "{INDEX_NAME}": {total_vectors}')
