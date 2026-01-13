import json
from dataclasses import dataclass
from typing import List
from src.utils.io import load_json

@dataclass
class Query:
    query_id: str
    text: str
    ground_truth: str = None

def load_queries(path: str) -> List[Query]:
    """
    Loads queries from a JSON file.
    Expected format: [{"id": "q1", "text": "...", "ground_truth": "..."}, ...]
    """
    data = load_json(path)
    queries = []
    for item in data:
        queries.append(Query(
            query_id=item.get("id"),
            text=item.get("text"),
            ground_truth=item.get("ground_truth")
        ))
    return queries
