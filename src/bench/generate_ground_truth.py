import os
import numpy as np
import faiss
from typing import List, Tuple
from src.common.util import load_vectors_from_txt, load_vectors_from_jsonl
from index import FlatIPIndex, build_flat_index


def get_dataset_info(filepath: str) -> Tuple[str, int, int]:
    basename = os.path.basename(filepath)
    name = os.path.splitext(basename)[0]
    if filepath.endswith('.jsonl'):
        vectors = load_vectors_from_jsonl(filepath)
    else:
        vectors = load_vectors_from_txt(filepath)
    arr = np.array(vectors, dtype=np.float32)
    return name, len(arr), arr.shape[1]


def generate_ground_truth(filepath: str, num_queries: int, k: int, output_dir: str):
    name, N, D = get_dataset_info(filepath)
    
    if filepath.endswith('.jsonl'):
        vectors = load_vectors_from_jsonl(filepath)
    else:
        vectors = load_vectors_from_txt(filepath)
    
    vectors_array = np.array(vectors, dtype=np.float32)
    
    if len(vectors_array) <= num_queries:
        print(f"Skipping {name}: not enough vectors ({len(vectors_array)}) for {num_queries} queries")
        return None
    
    query_vectors = vectors_array[:num_queries]
    database_vectors = vectors_array[num_queries:]
    
    index = build_flat_index(database_vectors)
    
    output_filename = f"{name}_N{N}_D{D}_K{k}.txt"
    output_path = os.path.join(output_dir, output_filename)
    
    os.makedirs(output_dir, exist_ok=True)
    
    with open(output_path, 'w') as f:
        for i, query in enumerate(query_vectors):
            results = index.search(query, k)
            line_parts = [f"{idx}:{score:.6f}" for idx, score in results]
            f.write(f"{i} {' '.join(line_parts)}\n")
    
    print(f"Saved ground truth for {name} (N={N}, D={D}, K={k}) to {output_path}")
    return output_path


def main():
    data_dir = "data"
    output_dir = "ground_truth"
    num_queries = 1000
    k = 10
    
    dataset_files = [
        "clusted_vectors_10_000_with_duplicates.text",
        "clustered_vectors_10_000.text",
        "mixed_vectors_10_000.text",
        "mixed_vectors_10_000_with_duplicates.text",
        "msmarco_sample_1000.jsonl",
        "normal_vectors_10_000.txt",
        "normal_vectors_10_000_with_duplicates.text",
    ]
    
    for filename in dataset_files:
        filepath = os.path.join(data_dir, filename)
        if not os.path.exists(filepath):
            print(f"Skipping {filepath} (not found)")
            continue
        
        try:
            generate_ground_truth(filepath, num_queries, k, output_dir)
        except Exception as e:
            print(f"Error processing {filepath}: {e}")


if __name__ == "__main__":
    main()