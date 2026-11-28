"""Pretrained weights. Nothing is downloaded implicitly: `likeness-capture fetch <model>` downloads, and
`resolve()` only finds what is already on disk (the Hugging Face cache or $LIKENESS_CAPTURE_WEIGHTS)."""

from __future__ import annotations

import os
from pathlib import Path

from .licenses import ModelCard

REGISTRY: dict[str, ModelCard] = {}


def register(card: ModelCard) -> ModelCard:
    REGISTRY[card.name] = card
    return card


def card_for(name: str) -> ModelCard:
    """The registered model card, or a KeyError listing the known names."""
    if name not in REGISTRY:
        raise KeyError(f"unknown model {name!r}; models: {', '.join(REGISTRY)}")
    return REGISTRY[name]


def weights_root() -> Path:
    return Path(os.environ.get("LIKENESS_CAPTURE_WEIGHTS", Path.home() / ".cache" / "likeness-capture"))


def resolve(name: str, filename: str | None = None) -> Path:
    """Local folder (or file) holding a model's weights. Raises with the fetch command if absent."""
    card = card_for(name)
    local = weights_root() / name
    if local.is_dir() and any(local.iterdir()):
        target = local / filename if filename else local
        if target.exists():
            return target
    if card.weights:
        from huggingface_hub import try_to_load_from_cache

        # The cached snapshot folder (fetch downloads only some of a repo's files, so look up one we keep).
        config = try_to_load_from_cache(card.weights, "config.json")
        if isinstance(config, str):
            path = Path(config).parent
            target = path / filename if filename else path
            if target.exists() and (filename or any(path.glob("*.safetensors"))):
                return target
    raise FileNotFoundError(
        f"weights for {name} ({card.weights or card.source}, {card.licence}) are not on this machine. "
        f"Run: likeness-capture fetch {name}"
    )


FETCH_TIMEOUT_S = 60  # per network read, not for the whole download


def fetch(name: str) -> Path:
    card = card_for(name)
    if card.url:
        import shutil
        import ssl
        import urllib.request

        import certifi

        dest = weights_root() / name / card.url.rsplit("/", 1)[-1]
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        ssl_ctx = ssl.create_default_context(cafile=certifi.where())
        try:
            with urllib.request.urlopen(card.url, context=ssl_ctx, timeout=FETCH_TIMEOUT_S) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        tmp.replace(dest)
        return dest.parent
    if not card.weights:
        raise ValueError(f"{name} has no downloadable weights")
    from huggingface_hub import list_repo_files, snapshot_download

    files = list_repo_files(card.weights)
    if any(f.endswith(".safetensors") for f in files):
        # Weights, configs and processor files only (repos often also carry .pt/.bin duplicates).
        return Path(snapshot_download(card.weights, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"]))
    return _fetch_bin_as_safetensors(name, card.weights)


def _fetch_bin_as_safetensors(name: str, repo: str) -> Path:
    """For repos that only publish pytorch_model.bin: download it and convert it once to safetensors in
    weights_root()/<name>/, which resolve() finds first. Loaded with torch's weights_only loader (tensors only,
    no pickled code); needs torch, which the dev dependency group provides."""
    import shutil

    from huggingface_hub import snapshot_download
    from safetensors.torch import save_file

    try:
        import torch
    except ImportError as e:
        raise RuntimeError(f"{repo} publishes only a PyTorch .bin; converting it needs torch (uv sync --group dev)") from e
    src = Path(snapshot_download(repo, allow_patterns=["*.json", "*.bin"]))
    dest = weights_root() / name
    dest.mkdir(parents=True, exist_ok=True)
    state = torch.load(src / "pytorch_model.bin", map_location="cpu", weights_only=True)
    save_file({k: v.contiguous() for k, v in state.items()}, str(dest / "model.safetensors"))
    for f in src.glob("*.json"):
        shutil.copy(f, dest / f.name)
    return dest
