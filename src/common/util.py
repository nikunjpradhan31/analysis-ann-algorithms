import json
import numpy as np
from typing import List, Tuple


def load_vectors_from_txt(filepath: str) -> List[List[float]]:
    vectors = []
    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if line:
                vectors.append([float(x) for x in line.split()])
    return vectors


def load_vectors_from_jsonl(filepath: str) -> List[List[float]]:
    vectors = []
    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
                if isinstance(data, list):
                    vectors.append([float(x) for x in data])
                elif isinstance(data, dict) and 'embedding' in data:
                    vectors.append([float(x) for x in data['embedding']])
                else:
                    vectors.append([float(x) for x in line.split()])
            except json.JSONDecodeError:
                vectors.append([float(x) for x in line.split()])
    return vectors


def create_database_and_query(filepath: str, num_queries: int = 1000) -> Tuple[np.ndarray, np.ndarray]:
    if filepath.endswith(('.txt', '.text')):
        vectors = load_vectors_from_txt(filepath)
    elif filepath.endswith('.jsonl'):
        vectors = load_vectors_from_jsonl(filepath)
    else:
        raise ValueError(f"Unsupported file format: {filepath}")

    if len(vectors) < num_queries:
        raise ValueError(f"Not enough vectors ({len(vectors)}) for {num_queries} queries")

    vectors_array = np.array(vectors, dtype=np.float32)
    query_vectors = vectors_array[:num_queries]
    database_vectors = vectors_array[num_queries:]
    return database_vectors, query_vectors