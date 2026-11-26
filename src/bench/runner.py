import time
import numpy as np
from typing import Dict, Any, Callable, List, Tuple, Optional, Type
from dataclasses import dataclass

from .metrics import recall_at_k, tie_aware_recall_at_k, load_ground_truth
from .timing import measure_latency, measure_throughput, measure_throughput_batched_search
from .memory import measure_rss_inprocess, measure_peak_rss_during_build, measure_index_serialized_size
from .hardware import get_hardware_info
from .results import RunMetadata, save_run_metadata, append_results, create_run_metadata, compute_dataset_checksum


@dataclass
class BenchmarkConfig:
    """Configuration for a benchmark run."""
    dataset_name: str
    dataset_path: str
    algorithm_name: str
    algorithm_class: Type
    algorithm_params: Dict[str, Any]
    k: int = 10
    num_queries: int = 1000
    warmup: int = 100
    num_runs: int = 5
    single_thread: bool = True
    batch_size: int = 1
    num_threads: int = 1
    seed: int = 42
    measure_memory: bool = True
    measure_peak_rss: bool = False
    ground_truth_dir: str = "ground_truth"


class BenchmarkRunner:
    """Orchestrates benchmark runs for ANN algorithms."""
    
    def __init__(self, config: BenchmarkConfig):
        self.config = config
        self.hardware_info = get_hardware_info()
    
    def load_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """Load database and query vectors from dataset."""
        from src.common.util import create_database_and_query
        database_vectors, query_vectors = create_database_and_query(
            self.config.dataset_path, 
            self.config.num_queries
        )
        return database_vectors, query_vectors
    
    def load_ground_truth(self) -> Tuple[List[List[int]], List[List[float]]]:
        """Load ground truth from file."""
        gt_filename = f"{self.config.dataset_name}_N*_D*_K{self.config.k}.txt"
        import glob
        gt_files = glob.glob(f"{self.config.ground_truth_dir}/{gt_filename}")
        
        if not gt_files:
            raise FileNotFoundError(f"No ground truth found for {self.config.dataset_name} with k={self.config.k}")
        
        gt_file = gt_files[0]
        return load_ground_truth(gt_file)
    
    def build_index(
        self, 
        database_vectors: np.ndarray,
        train_vectors: Optional[np.ndarray] = None
    ) -> Tuple[Any, Dict[str, float]]:
        """Build index and time each phase."""
        build_times = {"train": 0.0, "add": 0.0, "total": 0.0}
        
        # Create index instance
        index = self.config.algorithm_class(**self.config.algorithm_params)
        
        # Time training phase
        if hasattr(index, 'train') and train_vectors is not None:
            start = time.perf_counter()
            index.train(train_vectors)
            build_times["train"] = time.perf_counter() - start
        
        # Time add phase
        start = time.perf_counter()
        index.add(database_vectors)
        build_times["add"] = time.perf_counter() - start
        
        build_times["total"] = build_times["train"] + build_times["add"]
        
        return index, build_times
    
    def run_search(
        self, 
        index, 
        query_vectors: np.ndarray
    ) -> Tuple[List[List[int]], List[List[float]]]:
        """Run search on all queries and return predicted IDs and scores."""
        all_predicted_ids = []
        all_scores = []
        
        for i in range(query_vectors.shape[0]):
            results = index.search(query_vectors[i], self.config.k)
            ids = [r[0] for r in results]
            scores = [r[1] for r in results]
            all_predicted_ids.append(ids)
            all_scores.append(scores)
        
        return all_predicted_ids, all_scores
    
    def run(self) -> RunMetadata:
        """Execute full benchmark and return metadata."""
        # Load data
        database_vectors, query_vectors = self.load_data()
        N, D = database_vectors.shape
        Q = query_vectors.shape[0]
        
        # Load ground truth
        gt_ids, gt_scores = self.load_ground_truth()
        
        # Build index with timing
        train_vectors = database_vectors  # Use database as training if needed
        index, build_times = self.build_index(database_vectors, train_vectors)
        
        # Prepare search function for timing
        def search_fn(query, k):
            return index.search(query, k)
        
        # Measure latency
        latency_results = measure_latency(
            search_fn=search_fn,
            queries=query_vectors,
            k=self.config.k,
            warmup=self.config.warmup,
            num_runs=self.config.num_runs,
            single_thread=self.config.single_thread
        )
        
        # Measure throughput (single-threaded for comparison)
        throughput_results = measure_throughput(
            search_fn=search_fn,
            queries=query_vectors,
            k=self.config.k,
            batch_size=self.config.batch_size,
            num_threads=1 if self.config.single_thread else self.config.num_threads,
            warmup=self.config.warmup,
            num_runs=self.config.num_runs
        )
        
        # Run search for recall computation
        predicted_ids, predicted_scores = self.run_search(index, query_vectors)
        
        # Compute recall
        mean_recall, per_query_recall = recall_at_k(
            predicted_ids, gt_ids, self.config.k
        )
        
        # Tie-aware recall
        tie_mean_recall, tie_per_query, tie_info = tie_aware_recall_at_k(
            predicted_ids, gt_ids, gt_scores, self.config.k
        )
        
        # Memory measurement
        memory_results = {}
        peak_rss_results = {}
        if self.config.measure_memory:
            def build_fn():
                idx = self.config.algorithm_class(**self.config.algorithm_params)
                if hasattr(idx, 'train'):
                    idx.train(train_vectors)
                idx.add(database_vectors)
                return idx
            
            memory_results = measure_rss_inprocess(build_fn)
            
            if self.config.measure_peak_rss:
                peak_rss_results = measure_peak_rss_during_build(build_fn)
        
        # Serialized index size
        serialized_size = measure_index_serialized_size(index)
        
        # Create metadata
        metadata = create_run_metadata(
            dataset=self.config.dataset_name,
            dataset_path=self.config.dataset_path,
            algorithm=self.config.algorithm_name,
            algorithm_params=self.config.algorithm_params,
            N=N,
            D=D,
            k=self.config.k,
            Q=Q,
            seed=self.config.seed,
            build_time_train_s=build_times["train"],
            build_time_add_s=build_times["add"],
            build_time_total_s=build_times["total"],
            warmup=self.config.warmup,
            num_runs=self.config.num_runs,
            single_thread=self.config.single_thread,
            batch_size=self.config.batch_size,
            num_threads=self.config.num_threads,
            recall=mean_recall,
            recall_per_query=per_query_recall,
            tie_aware=True,
            tie_info=tie_info,
            latency_mean_us=latency_results["mean_us"],
            latency_median_us=latency_results["median_us"],
            latency_p50_us=latency_results["p50_us"],
            latency_p95_us=latency_results["p95_us"],
            latency_p99_us=latency_results["p99_us"],
            latency_min_us=latency_results["min_ns"] / 1000,
            latency_max_us=latency_results["max_ns"] / 1000,
            latency_std_us=latency_results["std_ns"] / 1000,
            median_of_run_means_us=latency_results["median_of_run_means_us"],
            throughput_mean_qps=throughput_results["mean_qps"],
            throughput_median_qps=throughput_results["median_qps"],
            throughput_std_qps=throughput_results["std_qps"],
            throughput_min_qps=throughput_results["min_qps"],
            throughput_max_qps=throughput_results["max_qps"],
            baseline_rss_mib=memory_results.get("baseline_rss_mib", 0),
            post_build_rss_mib=memory_results.get("post_build_rss_mib", 0),
            rss_delta_mib=memory_results.get("rss_delta_mib", 0),
            serialized_size_mib=serialized_size / (1024 * 1024),
            peak_rss_mib=peak_rss_results.get("peak_rss_mib", 0),
            cpu_model=self.hardware_info.get("cpu", {}).get("model_name", ""),
            cpu_cores=self.hardware_info.get("cpu", {}).get("cpu_cores", 0),
            logical_cores=self.hardware_info.get("cpu", {}).get("logical_cores", 0),
            total_ram_gib=self.hardware_info.get("memory", {}).get("total_gib", 0),
            faiss_threads=self.hardware_info.get("faiss_threads", 0),
            omp_num_threads=self.hardware_info.get("thread_env", {}).get("OMP_NUM_THREADS"),
            mkl_num_threads=self.hardware_info.get("thread_env", {}).get("MKL_NUM_THREADS"),
            openblas_num_threads=self.hardware_info.get("thread_env", {}).get("OPENBLAS_NUM_THREADS"),
        )
        
        return metadata


def run_benchmark(
    dataset_name: str,
    dataset_path: str,
    algorithm_name: str,
    algorithm_class: Type,
    algorithm_params: Dict[str, Any],
    k: int = 10,
    num_queries: int = 1000,
    **kwargs
) -> RunMetadata:
    """Convenience function to run a single benchmark."""
    config = BenchmarkConfig(
        dataset_name=dataset_name,
        dataset_path=dataset_path,
        algorithm_name=algorithm_name,
        algorithm_class=algorithm_class,
        algorithm_params=algorithm_params,
        k=k,
        num_queries=num_queries,
        **kwargs
    )
    
    runner = BenchmarkRunner(config)
    return runner.run()