"""The four built-in model families and their record codes, in one place (no imports, safe at config load).

``MODEL_CODES`` maps the family label of each shipped mechanism file (``models/<family>.toml``) to the model code
v0.7.1 wrote for it (run settings, spec.json, the bundle's ``variant``); ``MODEL_NAMES`` is its inverse. ``family``
and ``model_code`` turn a configured name (``[networkmodel.models] default_model``) or a code into the canonical
label or code, and refuse anything else: an unknown name is an error, never a family chosen in its place.
"""
from __future__ import annotations

MODEL_CODES = {"distributive": 0, "sequential": 1, "combinatorial": 2, "saturation": 4}
MODEL_NAMES = {code: name for name, code in MODEL_CODES.items()}
#: other spellings accepted for a family (earlier configs)
ALIASES = {"successive": "sequential", "saturating": "saturation"}


def family(model) -> str:
    """The canonical family label of a model name or code.

    Args:
        model (str | int): A family label or alias (any case, surrounding blanks ignored), or a model code.

    Returns:
        str: One of ``MODEL_CODES``.

    Raises:
        ValueError: If ``model`` names no family (the message lists the allowed names and codes).
    """
    if isinstance(model, bool):
        raise ValueError(f"unknown model {model!r}; use one of {sorted(MODEL_CODES)} (or the codes "
                         f"{sorted(MODEL_NAMES)})")
    if isinstance(model, int):
        if model in MODEL_NAMES:
            return MODEL_NAMES[model]
        raise ValueError(f"unknown model code {model}; supported {sorted(MODEL_NAMES)} ({MODEL_NAMES})")
    name = str(model).strip().lower()
    name = ALIASES.get(name, name)
    if name in MODEL_CODES:
        return name
    raise ValueError(f"unknown model {model!r}; use one of {sorted(MODEL_CODES)}"
                     f" (also accepted: {sorted(ALIASES)})")


def model_code(model) -> int:
    """The record code of a model name or code (see :func:`family`; raises ValueError for an unknown one)."""
    return MODEL_CODES[family(model)]
