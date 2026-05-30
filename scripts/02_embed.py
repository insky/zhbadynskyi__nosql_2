# scripts/02_embed.py
import os
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

# 1. Завантажити датасет
df = pd.read_parquet('data/arxiv_subset.parquet')

# 2. Підготувати тексти для кодування
texts = (df['title'] + ' [SEP] ' + df['abstract']).tolist()

# 3. Згенерувати ембеддинги текстів
model = SentenceTransformer('allenai/specter2_base')
embeddings = model.encode(texts, batch_size=64, show_progress_bar=True, normalize_embeddings=True)

# 5. Вивести в консоль
print(f'Загальна кількість оброблених текстів: {len(texts)}')
print(f'Розмірність ембеддингів: {embeddings.shape[1]}')
print(f'Норма першого ембеддингу: {np.linalg.norm(embeddings[0])}')

# 6. Зберегти отримані ембеддинги
os.makedirs('embeddings', exist_ok=True)
np.save('embeddings/embeddings.npy', embeddings)
