
import argparse
import json
import os
from datasets import load_dataset
import ollama


def sample_msmarco(num_samples: int, output: str, dim: int = 768, model: str = "embeddinggemma", seed: int = 42):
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

    with open(output, "w", encoding="utf-8") as f:
        for row in dataset:
            text = row["text"].strip()

            if not text:
                continue

            response = ollama.embed(
            model=model,
            input=text,
            dimensions=dim
            )
            embedding = response.embeddings[0]
            record = {
                "id": row["_id"],
                # "text": text,
                "embedding": embedding,
                "length": len(embedding),
            }

            f.write(json.dumps(record, ensure_ascii=False) + "\n")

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
        default="msmarco_sample.jsonl",
        help="Output JSONL file",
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
    
    args = parser.parse_args()

    os.makedirs("data", exist_ok=True)

    if not args.output.startswith("data/"):
        args.output = os.path.join("data", args.output)

    sample_msmarco(
        num_samples=args.num_samples,
        output=args.output,
        dim=args.dim,
        seed=args.seed,
    )


