
import numpy as np
import argparse
import json
import os
import random

def generate_normal_random_vectors(num_vectors, dimension, seed=42):
    """
    Generate a specified number of random vectors with normal distribution.

    Parameters:
    num_vectors (int): The number of random vectors to generate.
    dimension (int): The dimension of each vector.

    Returns:
    np.ndarray: An array of shape (num_vectors, dimension) containing the random vectors.
    """
    rng = np.random.default_rng(seed)
    vectors = rng.normal(size=(num_vectors, dimension))
    return vectors

def generate_clustered_vectors(num_vectors, dimension, num_clusters=0, cluster_std=0.1, seed=42):
    """
    Generate a specified number of random vectors clustered around random centroids.

    Parameters:
    num_vectors (int): The number of random vectors to generate.
    dimension (int): The dimension of each vector.
    num_clusters (int): The number of clusters to generate.
    cluster_std (float): The standard deviation of the clusters.
    seed (int): Random seed for reproducibility.

    Returns:
    np.ndarray: An array of shape (num_vectors, dimension) containing the clustered random vectors.
    """
    if num_vectors <= 0:
        return np.empty((0, dimension))
    rng = np.random.default_rng(seed)

    if num_clusters <= 0:
        num_clusters = max(1, num_vectors // 10)  # Default to 10% of the number of vectors if not specified

    # Generate random cluster centroids
    centroids = rng.normal(size=(num_clusters, dimension))

    # Assign each vector to a random cluster
    cluster_indices = rng.integers(low=0, high=num_clusters, size=num_vectors)

    # Generate vectors around the assigned centroids
    vectors = np.array([
        rng.normal(loc=centroids[cluster_idx], scale=cluster_std, size=dimension)
        for cluster_idx in cluster_indices
    ])

    return vectors

def generate_near_duplicate_vectors(num_vectors, dimension, num_duplicates,vector_function, duplicate_std=0.01, seed=42):
    """
    Generate a specified number of random vectors with some near-duplicate vectors.

    Parameters:
    num_vectors (int): The total number of random vectors to generate.
    dimension (int): The dimension of each vector.
    num_duplicates (int): The number of near-duplicate vectors to generate.
    duplicate_std (float): The standard deviation for generating near-duplicates.
    seed (int): Random seed for reproducibility.

    Returns:
    np.ndarray: An array of shape (num_vectors, dimension) containing the random vectors with near-duplicates.
    """
    if num_vectors <= 0:
        return np.empty((0, dimension))
    rng = np.random.default_rng(seed)

    # Generate unique random vectors
    unique_vectors = vector_function(num_vectors - num_duplicates, dimension, seed=seed)
    if unique_vectors.shape[0] == 0 and num_duplicates == 0:
        return unique_vectors
    # Ensure correct shape when slicing empty
    if num_duplicates == 0:
        return unique_vectors
    # Generate near-duplicate vectors
    duplicates = unique_vectors[:num_duplicates] + rng.normal(scale=duplicate_std, size=(num_duplicates, dimension))

    # Combine unique and duplicate vectors
    all_vectors = np.vstack((unique_vectors, duplicates))

    return all_vectors

def generate_duplicate_vectors(num_vectors, dimension, num_duplicates, vector_function, seed=42):
    """
    Generate a specified number of random vectors with exact duplicates.

    Parameters:
    num_vectors (int): The total number of random vectors to generate.
    dimension (int): The dimension of each vector.
    num_duplicates (int): The number of exact duplicate vectors to generate.
    vector_function (function): The function to generate unique random vectors.
    seed (int): Random seed for reproducibility.

    Returns:
    np.ndarray: An array of shape (num_vectors, dimension) containing the random vectors with exact duplicates.
    """
    if num_vectors <= 0:
        return np.empty((0, dimension))
    rng = np.random.default_rng(seed)

    # Generate unique random vectors
    unique_vectors = vector_function(num_vectors - num_duplicates, dimension, seed=seed)
    if num_duplicates == 0:
        return unique_vectors

    # Select some vectors to duplicate
    duplicate_indices = rng.choice(unique_vectors.shape[0], size=num_duplicates, replace=False)
    duplicates = unique_vectors[duplicate_indices]

    # Combine unique and duplicate vectors
    all_vectors = np.vstack((unique_vectors, duplicates))

    return all_vectors

def normalize_vectors(vectors):
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

def save_vectors_to_txt(vectors, output_file):
    """
    Save the generated vectors to a text file.

    Parameters:
    vectors (np.ndarray): The array of vectors to save.
    output_file (str): The path to the output text file.
    """
    with open(output_file, "w") as f:
        for vector in vectors:
            f.write(" ".join(map(str, vector)) + "\n")

def generate_vectors(num_samples, duplicates, vector_function, seed):
    if num_samples <= 0:
        return np.empty((0, args.dimension))
    if duplicates == 0:
        vectors = vector_function(num_samples, dimension=args.dimension, seed=seed)
    elif duplicates == 1:
        vectors = generate_near_duplicate_vectors(num_samples, dimension=args.dimension, num_duplicates=num_samples // 10, vector_function=vector_function, duplicate_std=0.01, seed=seed)
    elif duplicates == 2:
        vectors = generate_duplicate_vectors(num_samples, dimension=args.dimension, num_duplicates=num_samples // 10, vector_function=vector_function, seed=seed)
    elif duplicates == 3:
        random.seed(seed)
        split = random.randint(0, num_samples)
        vectors_duplicates = generate_duplicate_vectors(split, dimension=args.dimension, num_duplicates=split // 10, vector_function=vector_function, seed=seed)
        vectors_near_duplicates = generate_near_duplicate_vectors(num_samples - split, dimension=args.dimension, num_duplicates=(num_samples - split) // 10, vector_function=vector_function, duplicate_std=0.01, seed=seed)
        if len(vectors_duplicates) == 0:
            vectors = vectors_near_duplicates
        elif len(vectors_near_duplicates) == 0:
            vectors = vectors_duplicates
        else:
            vectors = np.vstack((vectors_duplicates, vectors_near_duplicates))
    return vectors

def generated_mixed_vectors(num_samples, duplicates, seed):
    if num_samples <= 0:
        return np.empty((0, args.dimension))
    random.seed(seed)
    split = random.randint(0, num_samples)
    normal_vectors = generate_vectors(num_samples-split, duplicates=duplicates, vector_function=generate_normal_random_vectors, seed=seed)
    clustered_vectors = generate_vectors(split, duplicates=duplicates, vector_function=generate_clustered_vectors, seed=seed)
    if len(normal_vectors) == 0:
        vectors = clustered_vectors
    elif len(clustered_vectors) == 0:
        vectors = normal_vectors
    else:
        vectors = np.vstack((normal_vectors, clustered_vectors))
    return vectors

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate random vectors for testing ANN algorithms"
    )

    parser.add_argument(
        "--num-samples", "-n",
        type=int,
        required=True,
        help="Number of vectors to generate",
    )

    parser.add_argument(
        "--vector-type", "-t",
        type=int,
        required=True,
        help="Type of vectors to generate (0 for normal, 1 for clustered, 2 for mixed)",
    )

    parser.add_argument(
        "--duplicates", "-d",
        type=int,
        required=False,
        default=0,
        help="Type of duplicates to generate(0 for none, 1 for near-duplicates, 2 for exact duplicates, 3 for mixed)",
    )

    parser.add_argument(
        "--output", "-o",
        type=str,
        default="vectors.txt",
        help="Output text file",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed",
    )

    parser.add_argument(
        "--dimension", "-dim",
        type=int,
        default=128,
        help="Dimension of the vectors",
    )

    args = parser.parse_args()

    os.makedirs("dataset_generation/data", exist_ok=True)

    if not args.output.startswith("dataset_generation/data/"):
        args.output = os.path.join("dataset_generation/data", args.output)


    if args.vector_type == 0:
        vectors = generate_vectors(args.num_samples, args.duplicates, generate_normal_random_vectors, args.seed)
    elif args.vector_type == 1:
        vectors = generate_vectors(args.num_samples, args.duplicates, generate_clustered_vectors, args.seed)
    elif args.vector_type == 2:
        vectors = generated_mixed_vectors(args.num_samples, args.duplicates, args.seed)

    normalized_vectors = normalize_vectors(vectors)
    save_vectors_to_txt(normalized_vectors, args.output)

