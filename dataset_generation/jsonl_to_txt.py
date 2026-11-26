import json
import math
import sys
from pathlib import Path


def normalize_vector(vec):
    norm = math.sqrt(sum(x * x for x in vec))
    if norm == 0:
        return vec
    return [x / norm for x in vec]


def jsonl_to_txt(input_path, output_path):
    vectors = []
    with open(input_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
                if isinstance(data, list):
                    vec = [float(x) for x in data]
                elif isinstance(data, dict) and 'embedding' in data:
                    vec = [float(x) for x in data['embedding']]
                else:
                    vec = [float(x) for x in line.split()]
                vectors.append(normalize_vector(vec))
            except json.JSONDecodeError:
                vec = [float(x) for x in line.split()]
                vectors.append(normalize_vector(vec))

    with open(output_path, 'w') as f:
        for vec in vectors:
            f.write(' '.join(str(x) for x in vec) + '\n')

    print(f"Processed {len(vectors)} vectors, dim={len(vectors[0]) if vectors else 0}")
    print(f"Output written to {output_path}")


if __name__ == '__main__':
    if len(sys.argv) != 3:
        print("Usage: python jsonl_to_txt.py <input.jsonl> <output.txt>")
        sys.exit(1)
    jsonl_to_txt(sys.argv[1], sys.argv[2])