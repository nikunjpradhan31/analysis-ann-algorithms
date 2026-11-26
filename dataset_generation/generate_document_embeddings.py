import argparse
import os
import numpy as np
from datasets import load_dataset
import ollama
from tqdm import tqdm


def sample_msmarco(num_samples: int, output: str, dim: int = 768, model: str = "embeddinggemma", seed: int = 42, batch_size: int = 100):
    if num_samples <= 0:
        raise ValueError("num_samples must be positive")

    dataset = load_dataset(
        "BeIR/msmarco",
        "corpus",
        split="corpus",
        streaming=True,
    )

    dataset = dataset.shuffle(seed=seed)

    count = 0
    batch_texts = []

    with open(output, "w", encoding="utf-8") as f:
        for row in tqdm(dataset, total=num_samples):
            text = row["text"].strip()

            if not text:
                continue

            batch_texts.append(text)

            if len(batch_texts) >= batch_size:
                response = ollama.embed(
                    model=model,
                    input=batch_texts,
                    dimensions=dim
                )
                embeddings = np.array(response.embeddings)
                norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
                normalized = embeddings / norms
                for embedding in normalized:
                    f.write(" ".join(map(str, embedding)) + "\n")
                    count += 1
                    if count >= num_samples:
                        break
                batch_texts = []
                if count >= num_samples:
                    break

        if batch_texts and count < num_samples:
            response = ollama.embed(
                model=model,
                input=batch_texts,
                dimensions=dim
            )
            embeddings = np.array(response.embeddings)
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            normalized = embeddings / norms
            for embedding in normalized:
                f.write(" ".join(map(str, embedding)) + "\n")
                count += 1
                if count >= num_samples:
                    break

    print(f"Saved {count} passages to {output}")
    return


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Sample passages from BEIR MS MARCO"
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
        default="embeddinggemma",
        help="Embedding model to use",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Batch size for embedding generation",
    )
    
    args = parser.parse_args()

    os.makedirs("dataset_generation/data", exist_ok=True)

    if not args.output.startswith("dataset_generation/data/"):
        args.output = os.path.join("dataset_generation/data", args.output)

    sample_msmarco(
        num_samples=args.num_samples,
        output=args.output,
        dim=args.dim,
        seed=args.seed,
        batch_size=args.batch_size,
    )

