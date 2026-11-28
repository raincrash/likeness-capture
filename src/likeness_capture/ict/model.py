"""The ICT-FaceKit morphable face model as likeness ships it, in NumPy.

Two views of the same model (USC ICT Vision & Graphics Lab, MIT licence):

- :class:`IctModel` (ict.json + ict.bin): the full 26,719-vertex mesh, ported from likeness's
  ``src/ict.ts`` (``IctModel``) and likeness-splat's ``trainer/likeness_splat/ict.py``.
- :class:`LandmarkModel` (ict-landmarks.json + .bin): the model sampled at the MediaPipe face-mesh
  landmarks, all the face fit needs (~0.4 MB), ported from likeness's ``src/landmarkModel.ts``.
  :meth:`IctModel.landmark_model` derives the same data from the full mesh (``LandmarkModel.fromIct``).

Model space: metres, y up, the face looking down +z (x is the subject's left).
positions = neutral + sum_k identity_k * id_k + sum_e weight_e * expr_e. Identity coefficients are
N(0, 1) PCA weights; expression weights are ARKit-style activations in [0, 1].
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

import numpy as np

# Little-endian dtypes of the arrays in ict.bin / ict-landmarks.bin.
_DTYPES = {"float32": "<f4", "uint32": "<u4", "uint16": "<u2", "int16": "<i2", "int8": "i1"}


def assets_dir() -> Path:
    """The bundled ICT-FaceKit files (src/likeness_capture/assets/ict)."""
    return Path(str(resources.files("likeness_capture") / "assets" / "ict"))


def _reader(meta: dict, buf: bytes):
    def arr(name: str) -> np.ndarray:
        a = meta["arrays"].get(name)
        if a is None:
            raise KeyError(f"model binary is missing array {name!r}")
        n = int(np.prod(a["shape"]))
        return np.frombuffer(buf, dtype=_DTYPES[a["dtype"]], count=n, offset=a["offset"]).reshape(a["shape"])

    return arr


@dataclass(frozen=True)
class LandmarkModel:
    """ICT-FaceKit sampled at the MediaPipe landmarks (L of them, L = 468 for the shipped files).

    Shapes: ``mp_index`` (L,), ``neutral`` (L, 3), ``expressions`` (E, L, 3), ``identities`` (I, L, 3).
    """

    expression_names: list[str]
    mp_index: np.ndarray  # (L,) MediaPipe face-mesh index of each model landmark
    neutral: np.ndarray  # (L, 3) float64, metres
    expressions: np.ndarray  # (E, L, 3) expression deltas
    identities: np.ndarray  # (I, L, 3) identity deltas per unit PCA coefficient

    @property
    def count(self) -> int:
        return len(self.mp_index)

    @property
    def n_expressions(self) -> int:
        return len(self.expression_names)

    @property
    def n_identity(self) -> int:
        return self.identities.shape[0]

    def base(self, identity: np.ndarray | None = None) -> np.ndarray:
        """neutral + sum_k identity_k * id_k: (L, 3). Extra coefficients are ignored, missing ones are 0."""
        if identity is None or len(identity) == 0:
            return self.neutral.copy()
        k = min(len(identity), self.n_identity)
        return self.neutral + np.einsum("i,ilc->lc", np.asarray(identity[:k], float), self.identities[:k])

    def posed(self, weights: np.ndarray, identity: np.ndarray | None = None) -> np.ndarray:
        """base(identity) + sum_e weights_e * expr_e: (L, 3). ``weights`` is (E,) in expression_names order."""
        return self.base(identity) + np.einsum("e,elc->lc", np.asarray(weights, float), self.expressions)


def load_landmark_model(folder: str | Path | None = None) -> LandmarkModel:
    """Reads ict-landmarks.json + ict-landmarks.bin (written by likeness's tools/convert_ict.py)."""
    folder = Path(folder) if folder else assets_dir()
    meta = json.loads((folder / "ict-landmarks.json").read_text())
    if meta.get("format") != "likeness-landmarks":
        raise ValueError(f"{folder / 'ict-landmarks.json'} is not a likeness landmark model")
    arr = _reader(meta, (folder / "ict-landmarks.bin").read_bytes())
    return LandmarkModel(
        expression_names=list(meta["expression_names"]),
        mp_index=np.asarray(meta["mediapipe_index"], dtype=np.int64),
        neutral=arr("neutral").astype(np.float64),
        expressions=arr("expressions").astype(np.float64),
        identities=arr("identities").astype(np.float64),
    )


@dataclass(frozen=True)
class IctModel:
    """The full ICT-FaceKit mesh. V vertices, T triangles, E expressions, I identity components."""

    expression_names: list[str]
    parts: dict[str, dict]  # part name -> {"verts": [a, b], "tris": [a, b]}
    tris: np.ndarray  # (T, 3) int64
    neutral: np.ndarray  # (V, 3) float32, metres
    normals: np.ndarray  # (V, 3) float32, neutral vertex normals
    expressions: np.ndarray  # (E, V, 3) float32, dense deltas (decoded from the sparse int16 storage)
    identities: np.ndarray  # (I, V, 3) float32
    landmark_faces: np.ndarray  # (468,) triangle of each MediaPipe landmark's embedding
    landmark_bary: np.ndarray  # (468, 3) barycentric coordinates in that triangle
    landmark_valid: np.ndarray  # (468,) bool

    @property
    def n_verts(self) -> int:
        return self.neutral.shape[0]

    def base(self, identity: np.ndarray | None = None) -> np.ndarray:
        """Neutral mesh with identity coefficients applied: (V, 3)."""
        if identity is None or len(identity) == 0:
            return self.neutral.copy()
        k = min(len(identity), self.identities.shape[0])
        return self.neutral + np.einsum("i,ivc->vc", np.asarray(identity[:k], np.float32), self.identities[:k])

    def evaluate(self, weights: np.ndarray, identity: np.ndarray | None = None) -> np.ndarray:
        """base(identity) + sum_e w_e * expr_e. weights (E,) or (B, E) -> (V, 3) or (B, V, 3)."""
        w = np.asarray(weights, np.float32)
        return self.base(identity) + np.einsum("...e,evc->...vc", w, self.expressions)

    def compute_normals(self, positions: np.ndarray) -> np.ndarray:
        """Area-weighted unit vertex normals of ``positions`` (V, 3) over the mesh topology."""
        a, b, c = (positions[self.tris[:, k]] for k in range(3))
        fn = np.cross(b - a, c - a)  # (T, 3), length = 2 * area
        n = np.zeros_like(positions, dtype=np.float64)
        for k in range(3):
            np.add.at(n, self.tris[:, k], fn)
        length = np.linalg.norm(n, axis=1, keepdims=True)
        return (n / np.where(length > 0, length, 1)).astype(positions.dtype)

    def part_triangles(self, names: list[str]) -> np.ndarray:
        """Indices (into tris) of the triangles of the named parts."""
        idx = []
        for name in names:
            if name not in self.parts:
                raise KeyError(f"ICT model has no part {name!r}; parts: {', '.join(self.parts)}")
            a, b = self.parts[name]["tris"]
            idx.append(np.arange(a, b))
        return np.concatenate(idx)

    def sample_landmarks(self, verts: np.ndarray) -> np.ndarray:
        """Interpolates the valid MediaPipe landmarks from per-vertex data (V, 3) -> (L, 3)."""
        f = self.landmark_faces[self.landmark_valid]
        corners = self.tris[f]  # (L, 3) vertex indices
        bary = self.landmark_bary[self.landmark_valid]  # (L, 3)
        return np.einsum("lb,lbc->lc", bary, np.asarray(verts, np.float64)[corners])

    def landmark_model(self) -> LandmarkModel:
        """The landmark-level model sampled from this mesh (likeness's ``LandmarkModel.fromIct``)."""
        return LandmarkModel(
            expression_names=list(self.expression_names),
            mp_index=np.flatnonzero(self.landmark_valid).astype(np.int64),
            neutral=self.sample_landmarks(self.neutral),
            expressions=np.stack([self.sample_landmarks(d) for d in self.expressions]),
            identities=np.stack([self.sample_landmarks(d) for d in self.identities]),
        )


def load_ict(folder: str | Path | None = None) -> IctModel:
    """Reads ict.json + ict.bin. Expressions are decoded to dense (E, V, 3) arrays (~18 MB)."""
    folder = Path(folder) if folder else assets_dir()
    meta = json.loads((folder / "ict.json").read_text())
    arr = _reader(meta, (folder / "ict.bin").read_bytes())
    n_v = meta["n_verts"]
    names = list(meta["expression_names"])
    ptr = arr("expr_ptr").astype(np.int64)  # (E + 1,) CSR offsets into expr_index / expr_delta
    index = arr("expr_index").astype(np.int64)  # (nnz,)
    delta = arr("expr_delta").astype(np.float32)  # (nnz, 3), int16 * expr_scales[e]
    expressions = np.zeros((len(names), n_v, 3), dtype=np.float32)
    for e, scale in enumerate(meta["expr_scales"]):
        a, b = ptr[e], ptr[e + 1]
        expressions[e, index[a:b]] = delta[a:b] * np.float32(scale)
    identities = arr("id_delta").astype(np.float32) * np.asarray(meta["id_scales"], np.float32)[:, None, None]
    lm = meta["landmarks"]
    return IctModel(
        expression_names=names,
        parts=meta["parts"],
        tris=arr("tris").astype(np.int64),
        neutral=arr("neutral").copy(),
        normals=arr("normals").copy(),
        expressions=expressions,
        identities=identities,
        landmark_faces=np.asarray(lm["faces"], np.int64),
        landmark_bary=np.asarray(lm["bary"], np.float64),
        landmark_valid=np.asarray(lm["valid"], bool),
    )
