"""ViTMatte image matting in MLX: ``preprocess`` -> ``VitMatteForImageMatting`` -> alpha."""

from .convert import convert, load
from .model import VITMATTE_SMALL_CONFIG, VitDetConfig, VitMatteConfig, VitMatteForImageMatting
from .processing import preprocess

__all__ = ["VITMATTE_SMALL_CONFIG", "VitDetConfig", "VitMatteConfig", "VitMatteForImageMatting", "convert", "load", "preprocess"]
