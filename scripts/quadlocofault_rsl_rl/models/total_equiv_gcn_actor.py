"""Compatibility imports for checkpoint configs saved with the old module path."""

from .egal_actor import (
    MirroredGaussianDistribution,
    BoundedMirroredGaussianDistribution,
)

__all__ = [
    "MirroredGaussianDistribution",
    "BoundedMirroredGaussianDistribution",
]
