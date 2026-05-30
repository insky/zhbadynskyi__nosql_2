# scripts/05_chunking.py
import os
import re
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer

load_dotenv()

MODEL_NAME = "allenai/specter2_base"
VECTOR_DIM = 768

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
model = SentenceTransformer(MODEL_NAME)
df = pd.read_parquet("data/arxiv_subset.parquet")

# Fixed-size chunking: фіксована кількість слів з невеликим перекриттям між чанками;
def split_into_fixed_chunks(text, chunk_size=100, overlap=20):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunk_words = words[i:i + chunk_size]
        chunk_text = " ".join(chunk_words)
        chunks.append(chunk_text)
    return chunks

# Semantic chunking: об’єднання речень до досягнення максимальної кількості слів, щоб зберегти зміст.
def split_into_semantic_chunks(text, max_chunk_size=100):
    sentences = re.split(r'(?<=[.!?]) +', text)
    chunks = []
    current_chunk = []
    current_length = 0

    for sentence in sentences:
        sentence_length = len(sentence.split())
        if current_length + sentence_length <= max_chunk_size:
            current_chunk.append(sentence)
            current_length += sentence_length
        else:
            if current_chunk:
                chunks.append(" ".join(current_chunk))
            current_chunk = [sentence]
            current_length = sentence_length

    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks

# Обробка чанків і формування векторів з метаданими
def process_chunks(df, split_function):
    vectors = []
    for _, row in tqdm(df.iterrows(), total=df.shape[0], desc="Articles"):
        abstract = row["abstract"]
        chunks = split_function(abstract)
        for i, chunk in enumerate(chunks):
            embedding = model.encode(chunk).tolist()
            metadata = {
                "arxiv_id": row["id"],
                "title": row["title"],
                "chunk_text": chunk,
                "chunk_number": i,
                "year": row["year"],
                "category": row["category"],
            }
            vectors.append((f"paper_{row['id']}_chunk_{i}", embedding, metadata))
    return vectors

# функція для завантаження векторів батчами
def batch_upload(index, vectors, batch_size=100):
    for start in tqdm(range(0, len(vectors), batch_size), desc="Завантаження в Pinecone"):
        end = min(start + batch_size, len(vectors))
        batch = vectors[start:end]
        index.upsert(vectors=batch)
        tqdm.write(f"Uploaded {len(batch)} chunks")

# функція кодування запиту в ембеддинг
def encode_query(query):
    return model.encode(query).tolist()

# функція пошуку з можливістю фільтрації
def search(index, query, top_k=5, filter=None):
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
        chunk_text = match["metadata"]["chunk_text"]
        score = match["score"]
        print(f"Id: {id}\nTitle: {title}\nChunk Text: {chunk_text}\nScore: {score}\n{'-'*80}")


spec=ServerlessSpec(cloud="aws", region="us-east-1")

if "arxiv-chunks-fixed" not in pc.list_indexes().names():
    pc.create_index("arxiv-chunks-fixed", dimension=VECTOR_DIM, metric="cosine", spec=spec)
index_fixed = pc.Index("arxiv-chunks-fixed")

if "arxiv-chunks-semantic" not in pc.list_indexes().names():
    pc.create_index("arxiv-chunks-semantic", dimension=VECTOR_DIM, metric="cosine", spec=spec)
index_semantic = pc.Index("arxiv-chunks-semantic")


longest_abstracts = (
    df.assign(abstract_len=df["abstract"].astype(str).str.len())
        .nlargest(30, "abstract_len")
        .drop(columns=["abstract_len"])
)

print("\nProcessing fixed-size chunks...")
chunks_fixed = process_chunks(longest_abstracts, split_into_fixed_chunks)
batch_upload(index_fixed, chunks_fixed)

print("\nProcessing semantic chunks...")
chunks_semantic = process_chunks(longest_abstracts, split_into_semantic_chunks)
batch_upload(index_semantic, chunks_semantic)

test_queries = [
    "teaching machines to recognize objects in pictures",
    "deep learning for natural language processing",
    "transformer models for computer vision"
]

for query in test_queries:
    print(f"\nSearch results for query: '{query}' (Fixed-size chunks)")
    results_fixed = search(index_fixed, query, top_k=5, filter=None)
    print_results(results_fixed)

    print(f"\nSearch results for query: '{query}' (Semantic chunks)")
    results_semantic = search(index_semantic, query, top_k=5, filter=None)
    print_results(results_semantic)
