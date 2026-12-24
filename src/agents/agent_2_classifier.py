"""Run the Kaggle model and keep both images in memory."""
from functools import lru_cache
from io import BytesIO

from PIL import Image

from src.model_service import ModelService


@lru_cache(maxsize=1)
def service():
    return ModelService()


def png(rgb):
    data = BytesIO()
    Image.fromarray(rgb).save(data, format="PNG")
    return data.getvalue()


def classify(state):
    pred, overlay = service().analyze(state["image"])
    return dict(prediction=pred, views={"Original": png(state["image"]), "Grad-CAM": png(overlay)},
                agent_trace=[dict(agent="classifier", status="Four scores")])
