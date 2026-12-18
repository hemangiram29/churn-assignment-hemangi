"""Task 5: Inference helper loading the saved model pipeline."""

from functools import lru_cache
from pathlib import Path
from typing import Any
import joblib

from src.preprocessing import customer_dict_to_dataframe


DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "churn_model.joblib"


@lru_cache(maxsize=2)
def _load_model(model_path: str):
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Saved model not found at '{path}'. Run 'python main.py' or 'python -m src.train' first."
        )
    return joblib.load(path)


def predict_churn(customer: dict[str, Any], model_path: str | Path = DEFAULT_MODEL_PATH) -> float:
    """
    Load the saved churn model and return the predicted churn probability (0.0 to 1.0)
    for a single customer dictionary.
    """
    model = _load_model(str(Path(model_path).resolve()))
    features_df = customer_dict_to_dataframe(customer)
    probability = float(model.predict_proba(features_df)[0, 1])
    return round(probability, 4)
