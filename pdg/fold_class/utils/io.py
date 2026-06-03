from typing import Optional, List
from pathlib import Path


def read_list(file_path: Optional[str]) -> List[str]:
    """Read file names from a text file, one per line."""
    if file_path is None:
        return None

    with open(file_path, "r") as f:
        return [line.strip() for line in f if line.strip()]


def write_list(output_list: List[str], output_path: str):
    with open(output_path, "w") as f:
        for item in output_list:
            f.write(item + "\n")


def format_time(seconds):
    """Convert seconds to hours, minutes, seconds format"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60

    if hours > 0:
        return f"{hours}h {minutes}m {secs:.2f}s"
    elif minutes > 0:
        return f"{minutes}m {secs:.2f}s"
    else:
        return f"{secs:.2f}s"


def list_directories(path="."):
    """List all directories under the specified path using pathlib."""
    return [p.name for p in Path(path).iterdir() if p.is_dir()]


def flatten_dict(nested_dict, prefix=""):
    """
    Convert a nested dictionary to a flat dictionary with keys joined by underscores.

    Args:
        nested_dict (dict): The nested dictionary to flatten
        prefix (str): Prefix for the keys in the current recursion level

    Returns:
        dict: A flattened dictionary
    """
    flat_dict = {}

    for key, value in nested_dict.items():
        new_key = f"{prefix}_{key}" if prefix else key

        if isinstance(value, dict):
            # Recursively flatten nested dictionaries
            flat_dict.update(flatten_dict(value, new_key))
        else:
            # Add the key-value pair to the flat dictionary
            flat_dict[new_key] = value

    return flat_dict
