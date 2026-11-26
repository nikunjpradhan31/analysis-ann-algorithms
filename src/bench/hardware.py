import os
import platform
import subprocess
import sys
from typing import Dict, Any, Optional


def get_cpu_info() -> Dict[str, Any]:
    """Get CPU model, cores, and frequency info."""
    info = {}
    
    # CPU model
    try:
        with open('/proc/cpuinfo', 'r') as f:
            for line in f:
                if line.startswith('model name') and 'model_name' not in info:
                    info['model_name'] = line.split(':')[1].strip()
                elif line.startswith('cpu cores') and 'cpu_cores' not in info:
                    info['cpu_cores'] = int(line.split(':')[1].strip())
                elif line.startswith('siblings') and 'logical_cores' not in info:
                    info['logical_cores'] = int(line.split(':')[1].strip())
    except Exception:
        pass
    
    # Fallback using platform
    if 'model_name' not in info:
        info['model_name'] = platform.processor()
    
    if 'cpu_cores' not in info:
        info['cpu_cores'] = os.cpu_count() or 0
    
    if 'logical_cores' not in info:
        info['logical_cores'] = os.cpu_count() or 0
    
    # CPU frequency
    try:
        with open('/proc/cpuinfo', 'r') as f:
            for line in f:
                if line.startswith('cpu MHz'):
                    info['cpu_mhz'] = float(line.split(':')[1].strip())
                    break
    except Exception:
        pass
    
    return info


def get_memory_info() -> Dict[str, Any]:
    """Get system memory info."""
    info = {}
    
    try:
        with open('/proc/meminfo', 'r') as f:
            for line in f:
                if line.startswith('MemTotal:'):
                    info['total_kb'] = int(line.split()[1])
                    info['total_bytes'] = info['total_kb'] * 1024
                    info['total_gib'] = info['total_bytes'] / (1024**3)
                elif line.startswith('MemAvailable:'):
                    info['available_kb'] = int(line.split()[1])
                    info['available_bytes'] = info['available_kb'] * 1024
    except Exception:
        pass
    
    return info


def get_os_info() -> Dict[str, Any]:
    """Get OS information."""
    return {
        "system": platform.system(),
        "release": platform.release(),
        "version": platform.version(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
    }


def get_thread_env_vars() -> Dict[str, Optional[str]]:
    """Get relevant thread-related environment variables."""
    env_vars = [
        'OMP_NUM_THREADS',
        'MKL_NUM_THREADS',
        'OPENBLAS_NUM_THREADS',
        'NUMEXPR_NUM_THREADS',
        'VECLIB_MAXIMUM_THREADS',
        'FAISS_NUM_THREADS',
    ]
    
    result = {}
    for var in env_vars:
        result[var] = os.environ.get(var)
    
    return result


def get_faiss_thread_count() -> Optional[int]:
    """Get current FAISS thread count."""
    try:
        import faiss
        # Some FAISS versions don't have omp_get_num_threads
        if hasattr(faiss, 'omp_get_num_threads'):
            return faiss.omp_get_num_threads()
        # Try to get from environment or default
        import os
        return int(os.environ.get('OMP_NUM_THREADS', '1'))
    except Exception:
        return None


def get_faiss_version() -> Optional[str]:
    """Get FAISS version."""
    try:
        import faiss
        return getattr(faiss, '__version__', 'unknown')
    except Exception:
        return None


def get_numpy_version() -> str:
    """Get NumPy version."""
    import numpy
    return numpy.__version__


def get_cpu_affinity() -> Optional[list]:
    """Get CPU affinity mask for current process."""
    try:
        import psutil
        process = psutil.Process(os.getpid())
        return list(process.cpu_affinity())
    except Exception:
        return None


def get_hardware_info() -> Dict[str, Any]:
    """
    Collect all hardware and environment information.
    
    Returns a dict with all relevant system information.
    """
    return {
        "cpu": get_cpu_info(),
        "memory": get_memory_info(),
        "os": get_os_info(),
        "thread_env": get_thread_env_vars(),
        "faiss_threads": get_faiss_thread_count(),
        "faiss_version": get_faiss_version(),
        "numpy_version": get_numpy_version(),
        "cpu_affinity": get_cpu_affinity(),
    }


def format_hardware_info(info: Dict[str, Any]) -> str:
    """Format hardware info as human-readable string."""
    lines = []
    
    lines.append("=== Hardware Information ===")
    cpu = info.get('cpu', {})
    lines.append(f"CPU Model:      {cpu.get('model_name', 'unknown')}")
    lines.append(f"Physical Cores: {cpu.get('cpu_cores', 'unknown')}")
    lines.append(f"Logical Cores:  {cpu.get('logical_cores', 'unknown')}")
    if 'cpu_mhz' in cpu:
        lines.append(f"CPU Freq:       {cpu['cpu_mhz']:.0f} MHz")
    
    mem = info.get('memory', {})
    if 'total_gib' in mem:
        lines.append(f"Total RAM:      {mem['total_gib']:.1f} GiB")
    
    os_info = info.get('os', {})
    lines.append(f"OS:             {os_info.get('system', 'unknown')} {os_info.get('release', 'unknown')}")
    lines.append(f"Python:         {os_info.get('python_version', 'unknown')} ({os_info.get('python_implementation', 'unknown')})")
    
    lines.append("\n=== Thread Configuration ===")
    thread_env = info.get('thread_env', {})
    for k, v in thread_env.items():
        lines.append(f"  {k}: {v if v is not None else 'unset'}")
    
    lines.append(f"FAISS threads:  {info.get('faiss_threads', 'unknown')}")
    lines.append(f"FAISS version:  {info.get('faiss_version', 'unknown')}")
    lines.append(f"NumPy version:  {info.get('numpy_version', 'unknown')}")
    
    affinity = info.get('cpu_affinity')
    if affinity:
        lines.append(f"CPU affinity:   {affinity}")
    
    return '\n'.join(lines)