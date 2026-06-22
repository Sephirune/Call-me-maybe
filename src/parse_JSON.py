import json
from .models import FunctionDef
from pathlib import Path


def load_prompts(path: Path) -> list[str]:
    """Loads the list of language prompts."""
    try:
        with open(path, 'r', encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list):
            print(f"Error: expected a list in {path}")
            return []
        return [
            item["prompt"] if isinstance(item, dict) else str(item)
            for item in data
        ]
    except FileNotFoundError:
        print(f"Error: file not found at {path}")
    except json.JSONDecodeError as e:
        print(f"Error: invalid JSON in {path}: {e}")
    return []


def load_definitions(path: Path) -> list[FunctionDef]:
    """Loads the list of function definitions."""
    try:
        with open(path, 'r', encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list):
            print(f"Error: expected a list in {path}")
            return []
        return [FunctionDef.model_validate(item) for item in data]
    except FileNotFoundError:
        print(f"Error: file not found at {path}")
    except json.JSONDecodeError as e:
        print(f"Error: invalid JSON in {path}: {e}")
    return []
