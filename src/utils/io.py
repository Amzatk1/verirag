import json
import yaml
from pathlib import Path
from typing import Any, Dict, List

def load_yaml(path: str) -> Dict[str, Any]:
    """
    Loads a YAML file.
    """
    with open(path, 'r') as f:
        return yaml.safe_load(f)

def save_jsonl(data: List[Dict[str, Any]], path: str):
    """
    Saves a list of dictionaries to a JSONL file.
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as f:
        for item in data:
            f.write(json.dumps(item) + '\n')

def load_jsonl(path: str) -> List[Dict[str, Any]]:
    """
    Loads a JSONL file.
    """
    data = []
    with open(path, 'r') as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data

def save_json(data: Any, path: str):
    """
    Saves data to a JSON file.
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as f:
        json.dump(data, f, indent=4)

def load_json(path: str) -> Any:
    """
    Loads a JSON file.
    """
    with open(path, 'r') as f:
        return json.load(f)
