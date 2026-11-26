import time
import numpy as np
import statistics
from typing import List, Tuple, Callable, Any, Dict
import threading


def measure_latency(
    search_fn: Callable[[np.ndarray, int], List[Tuple[int, float]]],
    queries: np.ndarray,
    k: int,
    warmup: int = 100,
    num_runs: int = 5,
    single_thread: bool = True
) -> Dict[str, Any]:
    """
    Measure single-query latency.
    
    Args:
        search_fn: Function that takes (query_vector, k) and returns List[(id, score)]
        queries: Query vectors array of shape (num_queries, dim)
        k: Number of neighbors to retrieve
        warmup: Number of warmup queries (default 100)
        num_runs: Number of timed runs (default 5)
        single_thread: Whether to enforce single-threaded search (default True)
    
    Returns:
        Dict with latency statistics including all individual latencies,
        mean, median, p50, p95, p99, and median-of-run-means.
    """
    num_queries = queries.shape[0]
    
    # Warmup
    warmup_count = min(warmup, num_queries)
    for i in range(warmup_count):
        _ = search_fn(queries[i], k)
    
    # If fewer queries than warmup, do additional warmup passes
    if num_queries < warmup:
        extra_warmup = warmup - num_queries
        for _ in range(extra_warmup):
            _ = search_fn(queries[0], k)
    
    # Set thread count for FAISS if single_thread
    original_omp_threads = None
    if single_thread:
        try:
            import faiss
            original_omp_threads = faiss.omp_get_num_threads()
            faiss.omp_set_num_threads(1)
        except Exception:
            pass
    
    all_latencies = []
    run_means = []
    
    for run in range(num_runs):
        run_latencies = []
        
        for i in range(num_queries):
            start = time.perf_counter_ns()
            _ = search_fn(queries[i], k)
            end = time.perf_counter_ns()
            run_latencies.append(end - start)
        
        all_latencies.extend(run_latencies)
        run_means.append(statistics.mean(run_latencies))
    
    # Restore thread count
    if single_thread and original_omp_threads is not None:
        try:
            import faiss
            faiss.omp_set_num_threads(original_omp_threads)
        except Exception:
            pass
    
    all_latencies_ns = np.array(all_latencies, dtype=np.float64)
    
    return {
        "latencies_ns": all_latencies_ns.tolist(),
        "latencies_us": (all_latencies_ns / 1000).tolist(),
        "latencies_ms": (all_latencies_ns / 1_000_000).tolist(),
        "mean_ns": float(np.mean(all_latencies_ns)),
        "mean_us": float(np.mean(all_latencies_ns) / 1000),
        "median_ns": float(np.median(all_latencies_ns)),
        "median_us": float(np.median(all_latencies_ns) / 1000),
        "p50_ns": float(np.percentile(all_latencies_ns, 50)),
        "p95_ns": float(np.percentile(all_latencies_ns, 95)),
        "p99_ns": float(np.percentile(all_latencies_ns, 99)),
        "p50_us": float(np.percentile(all_latencies_ns, 50) / 1000),
        "p95_us": float(np.percentile(all_latencies_ns, 95) / 1000),
        "p99_us": float(np.percentile(all_latencies_ns, 99) / 1000),
        "min_ns": float(np.min(all_latencies_ns)),
        "max_ns": float(np.max(all_latencies_ns)),
        "std_ns": float(np.std(all_latencies_ns)),
        "num_queries": num_queries,
        "num_runs": num_runs,
        "warmup": warmup,
        "single_thread": single_thread,
        "run_means_ns": [float(m) for m in run_means],
        "median_of_run_means_ns": float(np.median(run_means)),
        "median_of_run_means_us": float(np.median(run_means) / 1000),
    }


def measure_throughput(
    search_fn: Callable[[np.ndarray, int], List[Tuple[int, float]]],
    queries: np.ndarray,
    k: int,
    batch_size: int = 1,
    num_threads: int = 1,
    warmup: int = 100,
    num_runs: int = 5
) -> Dict[str, Any]:
    """
    Measure throughput (QPS) with batching and multi-threading.
    
    Args:
        search_fn: Function that takes (query_vector, k) and returns List[(id, score)]
        queries: Query vectors array of shape (num_queries, dim)
        k: Number of neighbors to retrieve
        batch_size: Number of queries per batch (default 1)
        num_threads: Number of threads to use (default 1)
        warmup: Number of warmup batches
        num_runs: Number of timed runs
    
    Returns:
        Dict with QPS statistics
    """
    num_queries = queries.shape[0]
    num_batches = (num_queries + batch_size - 1) // batch_size
    
    def run_batch(batch_queries):
        results = []
        for q in batch_queries:
            results.append(search_fn(q, k))
        return results
    
    # Warmup
    warmup_batches = min(warmup, num_batches)
    for b in range(warmup_batches):
        start_idx = b * batch_size
        end_idx = min(start_idx + batch_size, num_queries)
        _ = run_batch(queries[start_idx:end_idx])
    
    # Set FAISS threads
    original_omp_threads = None
    try:
        import faiss
        original_omp_threads = faiss.omp_get_num_threads()
        faiss.omp_set_num_threads(num_threads)
    except Exception:
        pass
    
    run_qps = []
    run_times = []
    
    for run in range(num_runs):
        start = time.perf_counter()
        
        for b in range(num_batches):
            start_idx = b * batch_size
            end_idx = min(start_idx + batch_size, num_queries)
            _ = run_batch(queries[start_idx:end_idx])
        
        end = time.perf_counter()
        elapsed = end - start
        qps = num_queries / elapsed
        run_qps.append(qps)
        run_times.append(elapsed)
    
    # Restore thread count
    if original_omp_threads is not None:
        try:
            import faiss
            faiss.omp_set_num_threads(original_omp_threads)
        except Exception:
            pass
    
    return {
        "qps_per_run": run_qps,
        "mean_qps": float(np.mean(run_qps)),
        "median_qps": float(np.median(run_qps)),
        "std_qps": float(np.std(run_qps)),
        "min_qps": float(np.min(run_qps)),
        "max_qps": float(np.max(run_qps)),
        "elapsed_per_run": run_times,
        "mean_elapsed": float(np.mean(run_times)),
        "num_queries": num_queries,
        "batch_size": batch_size,
        "num_threads": num_threads,
        "num_runs": num_runs,
        "warmup": warmup,
    }


def measure_throughput_batched_search(
    batched_search_fn: Callable[[np.ndarray, int], List[List[Tuple[int, float]]]],
    queries: np.ndarray,
    k: int,
    batch_size: int = 100,
    num_threads: int = 1,
    warmup: int = 10,
    num_runs: int = 5
) -> Dict[str, Any]:
    """
    Measure throughput using a batched search function (e.g., FAISS batch search).
    
    Args:
        batched_search_fn: Function that takes (queries_batch, k) and returns 
                          List[List[(id, score)]] for each query in batch
        queries: Query vectors array of shape (num_queries, dim)
        k: Number of neighbors to retrieve
        batch_size: Number of queries per batch (default 100)
        num_threads: Number of threads to use
        warmup: Number of warmup batches
        num_runs: Number of timed runs
    
    Returns:
        Dict with QPS statistics
    """
    num_queries = queries.shape[0]
    num_batches = (num_queries + batch_size - 1) // batch_size
    
    # Warmup
    warmup_batches = min(warmup, num_batches)
    for b in range(warmup_batches):
        start_idx = b * batch_size
        end_idx = min(start_idx + batch_size, num_queries)
        _ = batched_search_fn(queries[start_idx:end_idx], k)
    
    # Set FAISS threads
    original_omp_threads = None
    try:
        import faiss
        original_omp_threads = faiss.omp_get_num_threads()
        faiss.omp_set_num_threads(num_threads)
    except Exception:
        pass
    
    run_qps = []
    run_times = []
    
    for run in range(num_runs):
        start = time.perf_counter()
        
        for b in range(num_batches):
            start_idx = b * batch_size
            end_idx = min(start_idx + batch_size, num_queries)
            _ = batched_search_fn(queries[start_idx:end_idx], k)
        
        end = time.perf_counter()
        elapsed = end - start
        qps = num_queries / elapsed
        run_qps.append(qps)
        run_times.append(elapsed)
    
    # Restore thread count
    if original_omp_threads is not None:
        try:
            import faiss
            faiss.omp_set_num_threads(original_omp_threads)
        except Exception:
            pass
    
    return {
        "qps_per_run": run_qps,
        "mean_qps": float(np.mean(run_qps)),
        "median_qps": float(np.median(run_qps)),
        "std_qps": float(np.std(run_qps)),
        "min_qps": float(np.min(run_qps)),
        "max_qps": float(np.max(run_qps)),
        "elapsed_per_run": run_times,
        "mean_elapsed": float(np.mean(run_times)),
        "num_queries": num_queries,
        "batch_size": batch_size,
        "num_threads": num_threads,
        "num_runs": num_runs,
        "warmup": warmup,
    }