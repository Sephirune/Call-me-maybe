import json
from pydantic import ValidationError, model_validate
from .models import FunctionDef


def load_prompts(path: str) -> list[str]:
    """Loads the list of language prompts."""
    try:
        with open(path, 'r', encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list):
            print(f"Error: expected a list in {path}")
            return []
        return [str(item) for item in data]
    except FileNotFoundError:
        print(f"Error: file not found at {path}")
    except json.JSONDecodeError as e:
        print(f"Error: invalid JSON in {path}: {e}")
    return []


def load_definitions(path: str) -> list[FunctionDef]:
    """Loads the list of definitions prompts."""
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
