import time
from functools import wraps
from typing import Dict

# Global dictionary to store timings
_timings: Dict[str, float] = {}

def timer(name: str = None):
    """
    Decorator to time a function execution and store it in the global timings dictionary.
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            timer_name = name or func.__name__
            start_at = time.perf_counter()
            result = func(*args, **kwargs)
            duration = time.perf_counter() - start_at
            _timings[timer_name] = _timings.get(timer_name, 0) + duration
            return result
        return wrapper
    return decorator

def get_timings() -> Dict[str, float]:
    """
    Returns the accumulated timings.
    """
    return _timings

def clear_timings():
    """
    Resets the global timings.
    """
    _timings.clear()

def format_timings() -> str:
    """
    Returns a formatted string of the timings.
    """
    lines = ["Timings Breakdown:"]
    total = sum(_timings.values())
    for name, duration in sorted(_timings.items(), key=lambda x: x[1], reverse=True):
        percentage = (duration / total * 100) if total > 0 else 0
        lines.append(f"  - {name:25}: {duration:8.4f}s ({percentage:5.1f}%)")
    lines.append(f"  - {'TOTAL':25}: {total:8.4f}s")
    return "\n".join(lines)
