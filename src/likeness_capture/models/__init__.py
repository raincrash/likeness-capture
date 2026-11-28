"""MLX model ports. Importing this package registers their ModelCards (core.weights.REGISTRY).

Licences below are of the weights we load by default. Verify against upstream before changing a default.
"""

from ..core.licenses import ModelCard
from ..core.weights import register

SAM2_SMALL = register(ModelCard(
    "sam2.1-hiera-small", "Apache-2.0", "https://github.com/facebookresearch/sam2",
    weights="facebook/sam2.1-hiera-small"))
SAM2_TINY = register(ModelCard(
    "sam2.1-hiera-tiny", "Apache-2.0", "https://github.com/facebookresearch/sam2",
    weights="facebook/sam2.1-hiera-tiny"))
SAM2_LARGE = register(ModelCard(
    "sam2.1-hiera-large", "Apache-2.0", "https://github.com/facebookresearch/sam2",
    weights="facebook/sam2.1-hiera-large"))
VITMATTE_BASE = register(ModelCard(
    "vitmatte-base", "MIT", "https://github.com/hustvl/ViTMatte",
    weights="hustvl/vitmatte-base-composition-1k"))
VITMATTE_SMALL = register(ModelCard(
    "vitmatte-small", "MIT", "https://github.com/hustvl/ViTMatte",
    weights="hustvl/vitmatte-small-composition-1k"))
DEPTH_ANYTHING_V2_SMALL = register(ModelCard(
    "depth-anything-v2-small", "Apache-2.0", "https://github.com/DepthAnything/Depth-Anything-V2",
    weights="depth-anything/Depth-Anything-V2-Small-hf",
    note="Only the Small model is Apache-2.0; Base and Large are CC-BY-NC-4.0."))
FACE_LANDMARKER = register(ModelCard(
    "mediapipe-face-landmarker", "Apache-2.0", "https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker",
    url="https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"))
ICT_FACEKIT = register(ModelCard(
    "ict-facekit", "MIT", "https://github.com/ICT-VGL/ICT-FaceKit",
    note="Converted by likeness (tools/convert_ict.py); bundled under assets/ict."))
