"""Run the Kaggle model and keep the input and optional heatmap in memory."""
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
    views = {"Original": png(state["image"])}
    if pred["has_heat"]:
        views["Grad-CAM"] = png(overlay)
    return dict(prediction=pred, views=views,
                agent_trace=[dict(agent="classifier", status="Four scores")])
