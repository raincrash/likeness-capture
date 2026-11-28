"""SAM 2.1 (Segment Anything 2) ported to MLX, mirroring ``transformers.Sam2VideoModel``.

* :class:`Sam2Video`: streaming video predictor (``from_pretrained`` / ``init`` / ``add_prompt`` / ``propagate``).
* :class:`Sam2VideoModel`: the network; ``get_image_features`` and ``decode`` give single-image segmentation.
* :mod:`.convert`: loads transformers-format checkpoints.
"""

from .config import Sam2Config
from .model import Sam2VideoModel
from .predictor import Sam2Video, preprocess

__all__ = ["Sam2Config", "Sam2Video", "Sam2VideoModel", "preprocess"]
