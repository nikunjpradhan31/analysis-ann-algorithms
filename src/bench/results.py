import json
import os
import csv
import uuid
from datetime import datetime
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, asdict, field
import hashlib


@dataclass
class RunMetadata:
    """Metadata for a single benchmark run."""
    run_id: str
    timestamp: str
    dataset: str
    dataset_checksum: str
    algorithm: str
    algorithm_params: Dict[str, Any]
    N: int
    D: int
    k: int
    Q: int
    seed: int
    
    # Build settings
    build_time_train_s: float = 0.0
    build_time_add_s: float = 0.0
    build_time_total_s: float = 0.0
    
    # Search settings
    warmup: int = 100
    num_runs: int = 5
    single_thread: bool = True
    batch_size: int = 1
    num_threads: int = 1
    
    # Results
    recall: float = 0.0
    recall_per_query: List[float] = field(default_factory=list)
    tie_aware: bool = False
    tie_info: Dict[str, Any] = field(default_factory=dict)
    
    # Latency (single query)
    latency_mean_us: float = 0.0
    latency_median_us: float = 0.0
    latency_p50_us: float = 0.0
    latency_p95_us: float = 0.0
    latency_p99_us: float = 0.0
    latency_min_us: float = 0.0
    latency_max_us: float = 0.0
    latency_std_us: float = 0.0
    median_of_run_means_us: float = 0.0
    
    # Throughput
    throughput_mean_qps: float = 0.0
    throughput_median_qps: float = 0.0
    throughput_std_qps: float = 0.0
    throughput_min_qps: float = 0.0
    throughput_max_qps: float = 0.0
    
    # Memory
    baseline_rss_mib: float = 0.0
    post_build_rss_mib: float = 0.0
    rss_delta_mib: float = 0.0
    serialized_size_mib: float = 0.0
    peak_rss_mib: float = 0.0
    
    # Hardware
    cpu_model: str = ""
    cpu_cores: int = 0
    logical_cores: int = 0
    total_ram_gib: float = 0.0
    faiss_threads: int = 0
    omp_num_threads: Optional[str] = None
    mkl_num_threads: Optional[str] = None
    openblas_num_threads: Optional[str] = None
    
    # Status
    status: str = "success"
    error: str = ""
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def compute_dataset_checksum(filepath: str) -> str:
    """Compute SHA256 checksum of dataset file."""
    sha256 = hashlib.sha256()
    with open(filepath, 'rb') as f:
        for chunk in iter(lambda: f.read(8192), b''):
            sha256.update(chunk)
    return sha256.hexdigest()


def save_run_metadata(metadata: RunMetadata, output_dir: str = "results") -> str:
    """
    Save run metadata as JSON file.
    
    Returns the path to the saved file.
    """
    os.makedirs(output_dir, exist_ok=True)
    filename = f"{metadata.run_id}.json"
    filepath = os.path.join(output_dir, filename)
    
    with open(filepath, 'w') as f:
        json.dump(metadata.to_dict(), f, indent=2)
    
    return filepath


def append_results(
    metadata: RunMetadata,
    csv_path: str = "results/benchmark_results.csv"
) -> None:
    """
    Append run results to CSV file with consistent schema.
    Creates file with header if it doesn't exist.
    """
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    
    # Define CSV schema - flat fields for easy analysis
    fieldnames = [
        'run_id', 'timestamp', 'dataset', 'dataset_checksum',
        'algorithm', 'algorithm_params',
        'N', 'D', 'k', 'Q', 'seed',
        'build_time_train_s', 'build_time_add_s', 'build_time_total_s',
        'warmup', 'num_runs', 'single_thread', 'batch_size', 'num_threads',
        'recall', 'tie_aware',
        'latency_mean_us', 'latency_median_us', 'latency_p50_us',
        'latency_p95_us', 'latency_p99_us', 'latency_min_us',
        'latency_max_us', 'latency_std_us', 'median_of_run_means_us',
        'throughput_mean_qps', 'throughput_median_qps', 'throughput_std_qps',
        'throughput_min_qps', 'throughput_max_qps',
        'baseline_rss_mib', 'post_build_rss_mib', 'rss_delta_mib',
        'serialized_size_mib', 'peak_rss_mib',
        'cpu_model', 'cpu_cores', 'logical_cores', 'total_ram_gib',
        'faiss_threads', 'omp_num_threads', 'mkl_num_threads', 'openblas_num_threads',
        'status', 'error'
    ]
    
    # Convert metadata to row
    row = metadata.to_dict()
    
    # Serialize complex fields
    row['algorithm_params'] = json.dumps(row['algorithm_params'])
    row['recall_per_query'] = json.dumps(row['recall_per_query'])
    row['tie_info'] = json.dumps(row['tie_info'])
    
    # Ensure all fields exist
    for field in fieldnames:
        if field not in row:
            row[field] = ''
    
    file_exists = os.path.exists(csv_path)
    
    with open(csv_path, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow({k: row[k] for k in fieldnames})


def append_results_parquet(
    metadata: RunMetadata,
    parquet_path: str = "results/benchmark_results.parquet"
) -> None:
    """
    Append run results to Parquet file.
    Requires pyarrow or fastparquet.
    """
    try:
        import pandas as pd
    except ImportError:
        raise ImportError("pandas required for Parquet output")
    
    os.makedirs(os.path.dirname(parquet_path), exist_ok=True)
    
    row = metadata.to_dict()
    row['algorithm_params'] = json.dumps(row['algorithm_params'])
    row['recall_per_query'] = json.dumps(row['recall_per_query'])
    row['tie_info'] = json.dumps(row['tie_info'])
    
    df = pd.DataFrame([row])
    
    if os.path.exists(parquet_path):
        existing = pd.read_parquet(parquet_path)
        df = pd.concat([existing, df], ignore_index=True)
    
    df.to_parquet(parquet_path, index=False)


def load_results(csv_path: str = "results/benchmark_results.csv"):
    """Load results from CSV as list of dicts."""
    if not os.path.exists(csv_path):
        return []
    
    with open(csv_path, 'r') as f:
        reader = csv.DictReader(f)
        return list(reader)


def generate_run_id() -> str:
    """Generate unique run ID."""
    return f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"


def create_run_metadata(
    dataset: str,
    dataset_path: str,
    algorithm: str,
    algorithm_params: Dict[str, Any],
    N: int,
    D: int,
    k: int,
    Q: int,
    seed: int = 42,
    **kwargs
) -> RunMetadata:
    """Factory function to create RunMetadata with common fields."""
    return RunMetadata(
        run_id=generate_run_id(),
        timestamp=datetime.now().isoformat(),
        dataset=dataset,
        dataset_checksum=compute_dataset_checksum(dataset_path),
        algorithm=algorithm,
        algorithm_params=algorithm_params,
        N=N,
        D=D,
        k=k,
        Q=Q,
        seed=seed,
        **kwargs
    )