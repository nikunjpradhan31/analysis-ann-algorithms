import os
import subprocess
import sys
import pickle
import tempfile
from typing import Dict, Any, Optional, Tuple
import numpy as np


BYTES_PER_MIB = 1024 * 1024


def get_process_rss() -> int:
    """Get current process RSS in bytes."""
    try:
        with open('/proc/self/status', 'r') as f:
            for line in f:
                if line.startswith('VmRSS:'):
                    # VmRSS is in kB
                    return int(line.split()[1]) * 1024
    except Exception:
        pass
    
    # Fallback using psutil if available
    try:
        import psutil
        process = psutil.Process(os.getpid())
        return process.memory_info().rss
    except Exception:
        pass
    
    return 0


def measure_rss_inprocess(
    build_fn: callable,
    *args,
    **kwargs
) -> Dict[str, Any]:
    """
    Measure RSS before and after building an index in the current process.
    
    This is less accurate than subprocess isolation but works for any callable.
    
    Args:
        build_fn: Function that builds and returns the index
        *args, **kwargs: Arguments to pass to build_fn
    
    Returns:
        Dict with baseline_rss, post_build_rss, rss_delta (all in bytes and MiB)
    """
    # Force garbage collection before baseline
    import gc
    gc.collect()
    
    baseline = get_process_rss()
    
    # Build index
    index = build_fn(*args, **kwargs)
    
    # Force garbage collection after build
    gc.collect()
    
    post_build = get_process_rss()
    
    # Get serialized size
    serialized_size = measure_index_serialized_size(index)
    
    return {
        "baseline_rss_bytes": baseline,
        "baseline_rss_mib": baseline / BYTES_PER_MIB,
        "post_build_rss_bytes": post_build,
        "post_build_rss_mib": post_build / BYTES_PER_MIB,
        "rss_delta_bytes": post_build - baseline,
        "rss_delta_mib": (post_build - baseline) / BYTES_PER_MIB,
        "serialized_size_bytes": serialized_size,
        "serialized_size_mib": serialized_size / BYTES_PER_MIB,
    }


def measure_rss(
    build_fn: callable,
    *args,
    **kwargs
) -> Dict[str, Any]:
    """
    Measure RSS using subprocess isolation for accuracy.
    
    The build function must be a top-level function (not lambda or local function)
    that can be pickled and unpickled in a clean subprocess.
    
    Args:
        build_fn: Top-level function that builds and returns the index
        *args, **kwargs: Arguments to pass to build_fn
    
    Returns:
        Dict with baseline_rss, post_build_rss, rss_delta (all in bytes and MiB)
    """
    # Use a subprocess to isolate the index construction
    pickled_fn = pickle.dumps(build_fn)
    pickled_args = pickle.dumps(args)
    pickled_kwargs = pickle.dumps(kwargs)
    
    code = """
import sys
import pickle
import os
import tempfile

def get_rss():
    try:
        with open('/proc/self/status', 'r') as f:
            for line in f:
                if line.startswith('VmRSS:'):
                    return int(line.split()[1]) * 1024
    except Exception:
        pass
    return 0

pickled_fn = {pickled_fn!r}
pickled_args = {pickled_args!r}
pickled_kwargs = {pickled_kwargs!r}

build_fn = pickle.loads(pickled_fn)
args = pickle.loads(pickled_args)
kwargs = pickle.loads(pickled_kwargs)

baseline = get_rss()
index = build_fn(*args, **kwargs)
post_build = get_rss()

with tempfile.NamedTemporaryFile(delete=False, suffix='.index') as f:
    index_path = f.name
    if hasattr(index, 'serialize'):
        index.serialize(index_path)
    elif hasattr(index, 'index') and hasattr(index.index, 'serialize'):
        import faiss
        faiss.write_index(index.index, index_path)
    else:
        import faiss
        faiss.write_index(index, index_path)

serialized_size = os.path.getsize(index_path)
os.unlink(index_path)

print("BASELINE_RSS=" + str(baseline))
print("POST_BUILD_RSS=" + str(post_build))
print("SERIALIZED_SIZE=" + str(serialized_size))
""".format(pickled_fn=pickled_fn, pickled_args=pickled_args, pickled_kwargs=pickled_kwargs)
    
    result = subprocess.run(
        [sys.executable, '-c', code],
        capture_output=True,
        text=True,
        timeout=300
    )
    
    if result.returncode != 0:
        return {
            "error": result.stderr,
            "baseline_rss_bytes": 0,
            "post_build_rss_bytes": 0,
            "rss_delta_bytes": 0,
            "serialized_size_bytes": 0,
        }
    
    # Parse output
    baseline_rss = 0
    post_build_rss = 0
    serialized_size = 0
    
    for line in result.stdout.strip().split('\n'):
        if line.startswith('BASELINE_RSS='):
            baseline_rss = int(line.split('=')[1])
        elif line.startswith('POST_BUILD_RSS='):
            post_build_rss = int(line.split('=')[1])
        elif line.startswith('SERIALIZED_SIZE='):
            serialized_size = int(line.split('=')[1])
    
    return {
        "baseline_rss_bytes": baseline_rss,
        "baseline_rss_mib": baseline_rss / BYTES_PER_MIB,
        "post_build_rss_bytes": post_build_rss,
        "post_build_rss_mib": post_build_rss / BYTES_PER_MIB,
        "rss_delta_bytes": post_build_rss - baseline_rss,
        "rss_delta_mib": (post_build_rss - baseline_rss) / BYTES_PER_MIB,
        "serialized_size_bytes": serialized_size,
        "serialized_size_mib": serialized_size / BYTES_PER_MIB,
    }


def measure_index_serialized_size(index) -> int:
    """
    Measure serialized index size in bytes.
    
    Args:
        index: Index object with serialize method or FAISS index
    
    Returns:
        Size in bytes
    """
    with tempfile.NamedTemporaryFile(delete=False, suffix='.index') as f:
        path = f.name
    
    try:
        if hasattr(index, 'serialize'):
            index.serialize(path)
        elif hasattr(index, 'index') and hasattr(index.index, 'serialize'):
            import faiss
            faiss.write_index(index.index, path)
        else:
            import faiss
            faiss.write_index(index, path)
        
        size = os.path.getsize(path)
    finally:
        if os.path.exists(path):
            os.unlink(path)
    
    return size


def measure_peak_rss_during_build(
    build_fn: callable,
    *args,
    **kwargs
) -> Dict[str, Any]:
    """
    Measure peak RSS during index building using /usr/bin/time -v.
    
    Returns peak RSS in bytes and MiB.
    """
    # Write build script to temp file
    pickled_fn = pickle.dumps(build_fn)
    pickled_args = pickle.dumps(args)
    pickled_kwargs = pickle.dumps(kwargs)
    
    code = """
import pickle
import sys

pickled_fn = {pickled_fn!r}
pickled_args = {pickled_args!r}
pickled_kwargs = {pickled_kwargs!r}

build_fn = pickle.loads(pickled_fn)
args = pickle.loads(pickled_args)
kwargs = pickle.loads(pickled_kwargs)

index = build_fn(*args, **kwargs)
""".format(pickled_fn=pickled_fn, pickled_args=pickled_args, pickled_kwargs=pickled_kwargs)
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
        f.write(code)
        script_path = f.name
    
    try:
        result = subprocess.run(
            ['/usr/bin/time', '-v', sys.executable, script_path],
            capture_output=True,
            text=True,
            timeout=300
        )
        
        peak_rss_kb = 0
        for line in result.stderr.split('\n'):
            if 'Maximum resident set size' in line:
                # Format: "Maximum resident set size (kbytes): 123456"
                parts = line.split(':')
                if len(parts) > 1:
                    peak_rss_kb = int(parts[1].strip())
                    break
        
        return {
            "peak_rss_kb": peak_rss_kb,
            "peak_rss_bytes": peak_rss_kb * 1024,
            "peak_rss_mib": (peak_rss_kb * 1024) / BYTES_PER_MIB,
        }
    finally:
        os.unlink(script_path)


def format_bytes(bytes_val: int) -> str:
    """Format bytes as human readable string with MiB."""
    mib = bytes_val / BYTES_PER_MIB
    return f"{bytes_val} bytes ({mib:.2f} MiB)"


def get_memory_summary(rss_result: Dict, peak_result: Optional[Dict] = None) -> str:
    """Generate a human-readable memory summary."""
    lines = [
        f"  Baseline RSS:     {format_bytes(rss_result['baseline_rss_bytes'])}",
        f"  Post-build RSS:   {format_bytes(rss_result['post_build_rss_bytes'])}",
        f"  RSS Delta:        {format_bytes(rss_result['rss_delta_bytes'])}",
        f"  Serialized Size:  {format_bytes(rss_result['serialized_size_bytes'])}",
    ]
    
    if peak_result:
        lines.append(f"  Peak RSS (build): {format_bytes(peak_result['peak_rss_bytes'])}")
    
    return '\n'.join(lines)