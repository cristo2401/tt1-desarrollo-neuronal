"""Modelos estáticos reconstruibles desde ArchitectureSpec."""

from neurodev.models.cnn import build_cnn_seed_architecture
from neurodev.models.factory import build_model, build_organism
from neurodev.models.mlp import build_mlp_architecture

__all__ = [
    "build_cnn_seed_architecture",
    "build_mlp_architecture",
    "build_model",
    "build_organism",
]
