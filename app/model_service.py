import logging
from pathlib import Path

import joblib
import pandas as pd


logger = logging.getLogger(__name__)


class ModelService:
    def __init__(self, model_path: str):
        self.model_path = Path(model_path)
        self.model = None

    def load_model(self):
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model file not found: {self.model_path}")

        self.model = joblib.load(self.model_path)
        logger.info("Model loaded from %s", self.model_path)

    def predict(self, pclass: int, sex: str, age: float, fare: float) -> int:
        if self.model is None:
            raise RuntimeError("Model is not loaded")

        input_data = pd.DataFrame([{
            "Pclass": pclass,
            "Sex": sex,
            "Age": age,
            "Fare": fare,
        }])

        prediction = self.model.predict(input_data)[0]
        return int(prediction)