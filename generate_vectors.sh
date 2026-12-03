#!/bin/bash

# Script to generate various vector combinations for ANN algorithm testing
# Vector types: 0=normal, 1=clustered, 2=mixed
# Duplicate types: 0=none, 1=near-duplicates, 2=exact duplicates, 3=mixed

set -e

SAMPLE_SIZES=(1100 11000 110000 510000)
VECTOR_TYPES=(0 1 2)
DUPLICATE_TYPES=(0 1 2 3)
DIMENSION_TYPES=(64 128 256 384 768)

echo "Starting vector generation..."
echo "Sample sizes: ${SAMPLE_SIZES[@]}"
echo "Vector types: ${VECTOR_TYPES[@]} (0=normal, 1=clustered, 2=mixed)"
echo "Duplicate types: ${DUPLICATE_TYPES[@]} (0=none, 1=near-dup, 2=exact-dup, 3=mixed)"
echo "Dimension types: ${DIMENSION_TYPES[@]} (64,128,256,384,768)"
echo ""

for N in "${SAMPLE_SIZES[@]}"; do
    for D in "${DIMENSION_TYPES[@]}"; do
        echo "Generating vectors for sample size n=$N, dimension d=$D"
        for VT in "${VECTOR_TYPES[@]}"; do
            for DT in "${DUPLICATE_TYPES[@]}"; do
                # Skip known problematic combination: mixed vectors (vt=2) with mixed duplicates (dt=3)
                # This causes a bug in generate_vectors.py when random split is 0
                if [[ $VT -eq 2 && $DT -eq 3 ]]; then
                    echo "Skipping n=$N, vt=$VT, dt=$DT (known bug)"
                    continue
                fi
                
                OUTPUT="dataset_generation/data/vectors_n${N}_vt${VT}_dt${DT}_d${D}.txt"
                
                # Skip if file already exists
                if [[ -f "$OUTPUT" ]]; then
                    echo "Skipping $OUTPUT (already exists)"
                    continue
                fi
                
                echo "Generating: n=$N, vector_type=$VT, duplicates=$DT -> $OUTPUT"
                python dataset_generation/generate_vectors.py \
                    -n "$N" \
                    -t "$VT" \
                    -d "$DT" \
                    --dim "$D" \
                    -o "$OUTPUT"
            done
        done
    done
done

echo ""
echo "All vector generation complete!"
ls -la dataset_generation/data/vectors_*.txt