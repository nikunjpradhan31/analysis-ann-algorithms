import argparse
import os
import numpy as np
from datasets import load_dataset, load_from_disk
from sentence_transformers import SentenceTransformer
from tqdm import tqdm


CACHE_DIR = "dataset_generation/data/msmarco_cache"


def ensure_corpus_cached(cache_dir: str = CACHE_DIR, seed: int = 42):
    """Download the BEIR MS MARCO corpus once and cache it locally."""
    os.makedirs(cache_dir, exist_ok=True)
    # Only download if not already cached.
    if not os.listdir(cache_dir):
        print("Downloading MS MARCO corpus (one-time)...")
        ds = load_dataset("BeIR/msmarco", "corpus", split="corpus")
        ds = ds.shuffle(seed=seed)
        ds.save_to_disk(cache_dir)
        print(f"Cached corpus to {cache_dir}")
    else:
        print(f"Using cached corpus at {cache_dir}")


def iter_corpus_texts(cache_dir: str = CACHE_DIR, num_samples: int = None):
    """Yield text passages from the cached corpus, up to num_samples."""
    ds = load_from_disk(cache_dir)
    count = 0
    for row in ds:
        text = row["text"].strip()
        if not text:
            continue
        yield text
        count += 1
        if num_samples is not None and count >= num_samples:
            break


def encode_and_save(model_name: str, output: str, num_samples: int,
                    dim: int = 768, batch_size: int = 256, seed: int = 42,
                    cache_dir: str = CACHE_DIR, device: str = "cpu"):
    ensure_corpus_cached(cache_dir=cache_dir, seed=seed)

    model = SentenceTransformer(model_name, trust_remote_code=True, device=device)
    model.eval()

    os.makedirs(os.path.dirname(output) or ".", exist_ok=True)

    count = 0
    batch_texts = []
    with open(output, "w", encoding="utf-8") as f:
        for text in iter_corpus_texts(cache_dir=cache_dir, num_samples=num_samples):
            batch_texts.append(text)
            if len(batch_texts) >= batch_size:
                embeddings = model.encode(
                    batch_texts,
                    batch_size=batch_size,
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                    show_progress_bar=True,
                    truncate_dim=dim,
                )
                if embeddings.shape[1] != dim:
                    raise ValueError(
                        f"Model produced dimension {embeddings.shape[1]}, "
                        f"expected {dim}. Choose a matching model or --dim."
                    )
                for embedding in embeddings:
                    f.write(" ".join(map(str, embedding)) + "\n")
                    count += 1
                    if count >= num_samples:
                        break
                batch_texts = []
                if count >= num_samples:
                    break

        if batch_texts and count < num_samples:
            embeddings = model.encode(
                batch_texts,
                batch_size=batch_size,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=True,
                truncate_dim=dim,
            )
            for embedding in embeddings:
                if count >= num_samples:
                    break
                f.write(" ".join(map(str, embedding)) + "\n")
                count += 1

    print(f"Saved {count} passages to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Sample passages from BEIR MS MARCO and embed locally"
    )

    parser.add_argument(
        "--num-samples", "-n",
        type=int,
        required=True,
        help="Number of passages to sample",
    )

    parser.add_argument(
        "--output", "-o",
        type=str,
        default="msmarco_sample.txt",
        help="Output text file",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed",
    )

    parser.add_argument(
        "--dim",
        type=int,
        default=768,
        help="Embedding dimension",
    )

    parser.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen3-Embedding-4B",
        help="sentence-transformers model name",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="Batch size for embedding encoding",
    )

    parser.add_argument(
        "--cache-dir",
        type=str,
        default=CACHE_DIR,
        help="Local cache directory for the MS MARCO corpus",
    )

    args = parser.parse_args()

    import torch
    device = "xpu" if torch.xpu.is_available() else "cpu"
    print("XPU Available:", torch.xpu.is_available())
    if torch.xpu.is_available():
        print("Device Name:", torch.xpu.get_device_name(0))

    if not args.output.startswith("dataset_generation/data/"):
        args.output = os.path.join("dataset_generation/data", args.output)

    encode_and_save(
        model_name=args.model,
        output=args.output,
        num_samples=args.num_samples,
        dim=args.dim,
        batch_size=args.batch_size,
        seed=args.seed,
        cache_dir=args.cache_dir,
        device=device
    )
