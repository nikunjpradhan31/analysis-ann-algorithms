#!/bin/bash

# Script to generate document embedding vectors for ANN algorithm testing.
# Uses sentence-transformers locally (no ollama required) and caches the
# MS MARCO corpus so it is downloaded only once.

set -e

SAMPLE_SIZES=(1100 11000 51000)
DIMENSION_TYPES=(64 384 768)
MODEL="Qwen/Qwen3-Embedding-0.6B"
BATCH_SIZE=1024

echo "Starting document embedding generation..."
echo "Sample sizes: ${SAMPLE_SIZES[@]}"
echo "Dimension types: ${DIMENSION_TYPES[@]} (64,384,768)"
echo "Model: $MODEL"
echo "Batch size: $BATCH_SIZE"
echo ""

for N in "${SAMPLE_SIZES[@]}"; do
    for D in "${DIMENSION_TYPES[@]}"; do
        echo "Generating vectors for sample size n=$N, dimension d=$D"

        OUTPUT="dataset_generation/data/msmarco_sample_${N}_dim_${D}_qwen3_embedding.txt"

        # Skip if file already exists
        if [[ -f "$OUTPUT" ]]; then
            echo "Skipping $OUTPUT (already exists)"
            continue
        fi

        echo "Generating: n=$N, dim=$D -> $OUTPUT"
        python dataset_generation/generate_document_embeddings.py \
            -n "$N" \
            --dim "$D" \
            --model "$MODEL" \
            --batch-size "$BATCH_SIZE" \
            -o "$OUTPUT"
    done
done

echo ""
echo "All document embedding generation complete!"
ls -la dataset_generation/data/msmarco_sample_*.txt