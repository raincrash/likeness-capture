"""Licence bookkeeping: every model and dataset a run touches is recorded in <out>/LICENSES.json."""

from __future__ import annotations

from dataclasses import dataclass, field

# Licences we accept by default. Anything else needs --allow-noncommercial.
PERMISSIVE = {"MIT", "Apache-2.0", "BSD-3-Clause", "BSD-2-Clause", "CC-BY-4.0", "CC0-1.0"}


@dataclass(frozen=True)
class ModelCard:
    name: str
    licence: str  # SPDX id or a short name ("NTU-S-Lab-1.0", "CC-BY-NC-4.0", ...)
    source: str  # upstream repo or model page
    weights: str = ""  # Hugging Face repo id of the weights, if any
    url: str = ""  # direct download URL, for weights not on Hugging Face
    note: str = ""

    @property
    def permissive(self) -> bool:
        return self.licence in PERMISSIVE


@dataclass
class LicenseLog:
    entries: list[dict] = field(default_factory=list)

    def use(self, card: ModelCard, *, allow_noncommercial: bool = False) -> None:
        if not card.permissive and not allow_noncommercial:
            raise PermissionError(
                f"{card.name} is licensed {card.licence}, which is not a permissive licence. "
                "Pass --allow-noncommercial to use it anyway (the output inherits its terms)."
            )
        self.entries.append(
            {"name": card.name, "licence": card.licence, "source": card.source, "weights": card.weights, "note": card.note}
        )

    def extend(self, entries: list[dict]) -> None:
        self.entries.extend(entries)

    def manifest(self) -> dict:
        seen: dict[str, dict] = {}
        for e in self.entries:
            seen.setdefault(e["name"], e)
        models = list(seen.values())
        return {
            "models": models,
            "all_permissive": all(m["licence"] in PERMISSIVE for m in models),
        }
