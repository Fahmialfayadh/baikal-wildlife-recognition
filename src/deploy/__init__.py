"""Deployment package for Streamlit inference (Stage 2 models + Stage 3 aggregation)."""

from src.deploy.inference import BurstInferenceResult, FrameInferenceResult, predict_frames
from src.deploy.model_loader import ModelBundle, load_model_bundle

__all__ = [
    "BurstInferenceResult",
    "FrameInferenceResult",
    "ModelBundle",
    "load_model_bundle",
    "predict_frames",
]
