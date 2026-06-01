import json
from pydantic import ValidationError
from .models import FunctionDef


def load_json(path: str) -> List[FunctionDef]:
    """Loads a JSON file and validates its function definitions"""
    try:
        with open(parth, 'r', encoding="utf-8") as f:
            data = json.load(f)
        return [FunctionDef.model_validate(item) for item in data]
    except FileNotFoundError: