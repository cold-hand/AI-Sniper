"""Layer 2 desklib detector: adapter, torch wrappers, singleton loading."""

from .desklib import DesklibAIDetectionModel, DesklibDetectionMethod, DesklibTorchModel
from .loading import clear_layer2_models, load_desklib_model, load_desklib_tokenizer

__all__ = [
    "DesklibAIDetectionModel",
    "DesklibDetectionMethod",
    "DesklibTorchModel",
    "clear_layer2_models",
    "load_desklib_model",
    "load_desklib_tokenizer",
]
