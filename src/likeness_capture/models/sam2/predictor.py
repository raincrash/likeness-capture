"""Streaming video predictor: prompt some frames, then propagate one object through the video.

Mirrors ``transformers.Sam2VideoModel.forward`` / ``propagate_in_video_iterator`` for a single object, but
streams frames from disk and keeps only what the memory bank can still use:

* image features of the current frame only;
* per conditioning (prompted) frame: memory, object pointer and low-res mask;
* per tracked frame: memory and object pointer, dropped once it is further than
  ``max(num_maskmem, max_object_pointers_in_encoder)`` frames from the frame being processed.

Peak memory is therefore independent of the video length (about 0.6 MB per kept frame at 1024 px).
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import mlx.core as mx
import numpy as np

from .model import Sam2VideoModel
from .ops import bilinear_matrix

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)


def preprocess(image: np.ndarray, size: int) -> np.ndarray:
    """(H, W, 3) uint8 RGB -> (size, size, 3) float32, resized (area when shrinking) and ImageNet-normalised."""
    h, w = image.shape[:2]
    interp = cv2.INTER_AREA if size < max(h, w) else cv2.INTER_LINEAR
    x = cv2.resize(image, (size, size), interpolation=interp).astype(np.float32) / 255.0
    return (x - IMAGENET_MEAN) / IMAGENET_STD


def _read_rgb(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


class Sam2Video:
    """Track one object through a video with SAM 2.1 in MLX.

    >>> sam = Sam2Video.from_pretrained("sam2.1-hiera-small", dtype="float16")
    >>> sam.init(sorted(Path("frames").glob("*.png")))
    >>> sam.add_prompt(0, points=[[640, 360]], labels=[1])
    >>> for idx, logits in sam.propagate():  # logits: (H, W) float32, > 0 is the object
    ...     ...

    ``frames`` may be image paths (read lazily, one frame ahead in a background thread) or (H, W, 3) uint8 arrays.
    Prompts are in original frame pixels. ``add_prompt`` may also be called between items of ``propagate()``
    to correct the frame just yielded; propagation then continues from the corrected memory.
    """

    def __init__(self, model: Sam2VideoModel, max_cond_frames: int | None = None):
        self.model = model
        cfg = model.cfg
        self.image_size = cfg.image_size
        self.max_cond_frames = cfg.max_cond_frame_num if max_cond_frames is None else max_cond_frames
        self._keep = max(cfg.num_maskmem, cfg.max_object_pointers_in_encoder)
        self._pool = ThreadPoolExecutor(max_workers=1)
        self.frames: Sequence = []

    def close(self) -> None:
        """Stop the frame-reading thread. Also called on leaving ``with Sam2Video(...) as sam:``."""
        self._pool.shutdown(wait=True, cancel_futures=True)

    def __enter__(self) -> "Sam2Video":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    @classmethod
    def from_pretrained(cls, name_or_path: str | Path, dtype: str = "float32", **kwargs) -> "Sam2Video":
        """Load a transformers-format checkpoint: a registry name (see ``core.weights``) or a local folder."""
        from .convert import load

        return cls(load(name_or_path, dtype=dtype), **kwargs)

    # ------------------------------------------------------------------------------------------- session
    def init(self, frames: Sequence[str | Path | np.ndarray]) -> None:
        """Start a session on ``frames`` (forgets all prompts and memories)."""
        self.frames = list(frames)
        self.num_frames = len(self.frames)
        self.height, self.width = self._raw(0).shape[:2]
        self.cond: dict[int, dict] = {}  # prompted frames, in prompt order (the memory order of the reference)
        self.non_cond: dict[int, dict] = {}  # tracked frames near the current one
        self.tracked: set[int] = set()
        self._feat_idx, self._feat = None, None
        self._prefetch = None

    def add_prompt(self, frame_idx: int, points=None, labels=None, box=None) -> np.ndarray:
        """Prompt ``frame_idx`` with points (N, 2) + labels (N,) (1 = object, 0 = background) and/or a box
        (x0, y0, x1, y1), in original pixels. Replaces earlier prompts on that frame. Returns its (H, W) logits."""
        sx, sy = np.float32(self.image_size / self.width), np.float32(self.image_size / self.height)
        coords, labs = [], []
        if box is not None:  # a box is two corner points labelled 2 and 3, placed before any clicks
            coords.append(np.asarray(box, np.float32).reshape(2, 2))
            labs.append(np.array([2, 3], np.int32))
        if points is not None:
            pts = np.asarray(points, np.float32).reshape(-1, 2)
            coords.append(pts)
            labs.append(np.ones(len(pts), np.int32) if labels is None else np.asarray(labels, np.int32).reshape(-1))
        if not coords:
            raise ValueError("add_prompt needs points or a box")
        coords = np.concatenate(coords) * np.array([sx, sy], np.float32)
        point_inputs = (mx.array(coords[None]), mx.array(np.concatenate(labs)[None]))

        init_cond = frame_idx not in self.tracked
        out = self._run_frame(frame_idx, point_inputs, init_cond, reverse=False)
        # Corrections on tracked frames also become conditioning frames (SAM 2.1's
        # add_all_frames_to_correct_as_cond); transformers would keep them as non-conditioning outputs.
        self.non_cond.pop(frame_idx, None)
        self.cond[frame_idx] = out
        self._encode_memory(frame_idx, out, from_prompt=True)
        return self._to_original(out["pred_masks"])

    def propagate(self, start: int | None = None, reverse: bool = False,
                  max_frames: int | None = None) -> Iterator[tuple[int, np.ndarray]]:
        """Yield (frame_idx, (H, W) float32 mask logits) from ``start`` (default: first prompted frame)."""
        if not self.cond:
            raise ValueError("add a prompt before propagating")
        start = min(self.cond) if start is None else start
        n = self.num_frames if max_frames is None else max_frames
        order = range(start, max(start - n, 0) - 1, -1) if reverse else range(start, min(start + n, self.num_frames - 1) + 1)
        if reverse and start == 0:
            order = []
        for t in order:
            if t in self.cond:  # prompted: reuse its output (re-prompting already recomputed it)
                yield t, self._to_original(self.cond[t]["pred_masks"])
                continue
            out = self._run_frame(t, None, init_cond=False, reverse=reverse)
            self.non_cond[t] = out
            self.tracked.add(t)
            self._encode_memory(t, out, from_prompt=False)
            self._prune(t)
            yield t, self._to_original(out["pred_masks"])

    # ------------------------------------------------------------------------------------------- internals
    def _raw(self, idx: int) -> np.ndarray:
        f = self.frames[idx]
        return f if isinstance(f, np.ndarray) else _read_rgb(Path(f))

    def _pixels(self, idx: int) -> mx.array:
        """(1, S, S, 3) model input for frame ``idx``; the next frame is decoded in the background."""
        if self._prefetch is not None and self._prefetch[0] == idx:
            x = self._prefetch[1].result()
        else:
            x = preprocess(self._raw(idx), self.image_size)
        self._prefetch = None
        for nxt in (idx + 1, idx - 1):
            if 0 <= nxt < self.num_frames and nxt not in self.cond and nxt not in self.non_cond:
                self._prefetch = (nxt, self._pool.submit(lambda i=nxt: preprocess(self._raw(i), self.image_size)))
                break
        return mx.array(x[None])

    def _features(self, idx: int):
        if self._feat_idx != idx:
            dtype = self.model.no_memory_embedding.dtype
            self._feat = self.model.get_image_features(self._pixels(idx).astype(dtype))
            mx.eval(self._feat)
            self._feat_idx = idx
        return self._feat

    def _run_frame(self, t: int, point_inputs, init_cond: bool, reverse: bool) -> dict:
        """``_run_single_frame_inference`` for one object: memory conditioning + SAM head."""
        m, cfg = self.model, self.model.cfg
        feats, pos = self._features(t)
        top = feats[-1]
        if init_cond:
            pix = top + m.no_memory_embedding
        else:
            pix = self._condition(t, top, pos[-1], reverse)
        n_pts = 0 if point_inputs is None else point_inputs[1].shape[1]
        multimask = (cfg.multimask_output_in_sam and (init_cond or cfg.multimask_output_for_tracking)
                     and cfg.multimask_min_pt_num <= n_pts <= cfg.multimask_max_pt_num)
        pts, labs = point_inputs if point_inputs is not None else (None, None)
        if pts is not None:
            pts = pts.astype(top.dtype)
        out = m.single_frame_forward([feats[0], feats[1], pix], pts, labs, multimask)
        mx.eval(out)
        return out

    def _condition(self, t: int, top: mx.array, top_pos: mx.array, reverse: bool) -> mx.array:
        """``_prepare_memory_conditioned_features``: gather memories and object pointers, run memory attention."""
        m, cfg = self.model, self.model.cfg
        cond, unselected = self._select_cond(t)
        entries = [(0, out) for out in cond.values()]
        for r in range(cfg.num_maskmem - 1, 0, -1):
            prev = t + r if reverse else t - r
            entries.append((r, self.non_cond.get(prev, unselected.get(prev))))
        memories, memory_pos = [], []
        for r, out in entries:
            if out is None:
                continue
            memories.append(out["maskmem_features"])
            # r == 0 (conditioning frames) indexes the last temporal slot, as in the reference.
            memory_pos.append(out["maskmem_pos_enc"] + m.memory_temporal_positional_encoding[r - 1, 0])

        sign = -1 if reverse else 1
        max_ptr = min(self.num_frames, cfg.max_object_pointers_in_encoder)
        offsets, ptrs = [], []
        for idx, out in self.cond.items():
            if (idx >= t) if reverse else (idx <= t):
                offsets.append((t - idx) * sign)
                ptrs.append(out["object_pointer"])
        for d in range(1, max_ptr):
            ref = t + d if reverse else t - d
            if ref < 0 or ref >= self.num_frames:
                break
            if ref in self.non_cond:
                offsets.append(d)
                ptrs.append(self.non_cond[ref]["object_pointer"])
        n_ptr_tokens = 0
        if ptrs:
            tok, tok_pos = m.object_pointer_tokens(ptrs, offsets, max_ptr)
            memories.append(tok)
            memory_pos.append(tok_pos)
            n_ptr_tokens = tok.shape[1]
        return m.condition_on_memory(top, top_pos, memories, memory_pos, n_ptr_tokens)

    def _select_cond(self, t: int) -> tuple[dict, dict]:
        """``_select_closest_cond_frames``: at most ``max_cond_frames`` prompted frames, nearest to ``t``."""
        k = self.max_cond_frames
        if k == -1 or len(self.cond) <= k:
            return self.cond, {}
        sel = {}
        before = max((i for i in self.cond if i < t), default=None)
        after = min((i for i in self.cond if i >= t), default=None)
        for i in (before, after):
            if i is not None:
                sel[i] = self.cond[i]
        rest = sorted((i for i in self.cond if i not in sel), key=lambda i: abs(i - t))[: k - len(sel)]
        sel.update((i, self.cond[i]) for i in rest)
        return sel, {i: v for i, v in self.cond.items() if i not in sel}

    def _encode_memory(self, t: int, out: dict, from_prompt: bool) -> None:
        feats, _ = self._features(t)
        mem, mem_pos = self.model.encode_new_memory(feats[-1], out.pop("high_res_masks"), out["object_score_logits"],
                                                    binarize=from_prompt)
        out["maskmem_features"], out["maskmem_pos_enc"] = mem, mem_pos
        mx.eval(mem, mem_pos)

    def _prune(self, t: int) -> None:
        for i in [i for i in self.non_cond if abs(i - t) > self._keep]:
            del self.non_cond[i]

    def _to_original(self, low_res: mx.array) -> np.ndarray:
        """(1, 1, 4h, 4w) logits -> (H, W) float32, via S x S like the reference post-processing."""
        s, (lh, lw) = self.image_size, low_res.shape[-2:]
        ah = bilinear_matrix(self.height, s) @ bilinear_matrix(s, lh)  # (H, lh)
        aw = bilinear_matrix(self.width, s) @ bilinear_matrix(s, lw)  # (W, lw)
        x = mx.array(ah) @ low_res[0, 0].astype(mx.float32) @ mx.array(aw).T
        return np.array(x)
