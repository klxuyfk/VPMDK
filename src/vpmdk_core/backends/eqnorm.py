"""Eqnorm backend builder."""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from types import FunctionType, SimpleNamespace
from typing import Any, Dict


def _root():
    return sys.modules["vpmdk_core"]


def _normalize_eqnorm_key(value: str) -> str:
    """Return a separator-insensitive Eqnorm lookup key."""

    return _root().re.sub(r"[^a-z0-9]+", "", str(value).strip().casefold())


def _match_eqnorm_variant(value: str | None) -> str | None:
    """Return a canonical Eqnorm variant when a value matches one."""

    root = _root()
    if not value:
        return None

    normalized = _normalize_eqnorm_key(value)
    for variant, aliases in root._EQNORM_VARIANT_ALIASES.items():
        if normalized in {_normalize_eqnorm_key(alias) for alias in aliases}:
            return variant
    return None


def _normalize_eqnorm_variant(value: str) -> str:
    """Validate and normalize an Eqnorm model variant."""

    root = _root()
    variant = _match_eqnorm_variant(value)
    if variant is not None:
        return variant

    supported = ", ".join(sorted(root._EQNORM_VARIANT_ALIASES))
    raise ValueError(f"Invalid EQNORM_VARIANT value: {value!r}. Available: {supported}")


def _resolve_eqnorm_named_model_spec(model_name: str) -> Dict[str, Any] | None:
    """Return Eqnorm named-model metadata for a model key or alias."""

    root = _root()
    normalized = _normalize_eqnorm_key(model_name)
    for spec in root._EQNORM_NAMED_MODELS.values():
        aliases = [
            spec["display_name"],
            spec.get("model_variant", ""),
            spec.get("model_name", ""),
            *spec.get("aliases", []),
        ]
        if normalized in {_normalize_eqnorm_key(alias) for alias in aliases if alias}:
            return spec
    return None


def _resolve_eqnorm_download_url(spec: Dict[str, Any]) -> str:
    """Return the best available download URL for an Eqnorm named model."""

    root = _root()
    article_api_url = spec.get("article_api_url")
    expected_filename = spec["checkpoint_filename"]
    if article_api_url:
        request = root.urllib.request.Request(article_api_url, headers={"User-Agent": "vpmdk"})
        try:
            with root.urllib.request.urlopen(request) as response:
                payload = root.json.load(response)
            for file_info in payload.get("files", []):
                if file_info.get("name") == expected_filename and file_info.get("download_url"):
                    return str(file_info["download_url"])
        except Exception:
            pass

    return spec["checkpoint_url"]


def _ensure_eqnorm_named_model_checkpoint(model_name: str) -> tuple[Dict[str, Any], str]:
    """Download a known Eqnorm named model into the standard cache when needed."""

    root = _root()
    spec = _resolve_eqnorm_named_model_spec(model_name)
    if spec is None:
        supported = ", ".join(
            sorted(named_spec["display_name"] for named_spec in root._EQNORM_NAMED_MODELS.values())
        )
        raise ValueError(f"Unsupported Eqnorm model '{model_name}'. Available: {supported}")

    cache_dir = root.os.path.expanduser("~/.cache/eqnorm")
    root.os.makedirs(cache_dir, exist_ok=True)
    checkpoint_path = root.os.path.join(cache_dir, spec["checkpoint_filename"])
    _warn_about_legacy_eqnorm_cache(checkpoint_path)
    if not root.os.path.exists(checkpoint_path) or root.os.path.getsize(checkpoint_path) == 0:
        print(f"Eqnorm checkpoint not found, downloading to {checkpoint_path} ...")
        root._download_file_to_path(_resolve_eqnorm_download_url(spec), checkpoint_path)
    return spec, checkpoint_path


def _resolve_eqnorm_variant(
    model_value: str,
    bcar_tags: Dict[str, str],
    *,
    named_variant: str | None = None,
) -> str:
    """Resolve the Eqnorm architecture variant from BCAR tags or a checkpoint path."""

    root = _root()
    explicit_variant = bcar_tags.get("EQNORM_VARIANT")
    if explicit_variant:
        resolved = _normalize_eqnorm_variant(explicit_variant)
        if named_variant is not None and resolved != named_variant:
            raise ValueError(
                f"EQNORM_VARIANT={explicit_variant!r} does not match named model variant "
                f"{named_variant!r}."
            )
        return resolved

    if named_variant is not None:
        return named_variant

    candidate = root.os.path.basename(model_value)
    while candidate:
        inferred = _match_eqnorm_variant(candidate)
        if inferred is not None:
            return inferred
        stem, ext = root.os.path.splitext(candidate)
        if not ext:
            break
        candidate = stem

    supported = ", ".join(sorted(root._EQNORM_VARIANT_ALIASES))
    raise ValueError(
        "Eqnorm local checkpoints require EQNORM_VARIANT set to one of "
        f"{supported} when the variant cannot be inferred from the filename."
    )


_EQNORM_CREATION_LOCK = Lock()
_UNSUPPORTED_LOCAL_CHECKPOINT = (
    "This Eqnorm calculator's checkpoint lookup cannot be isolated. "
    "Install an Eqnorm release that supports VPMDK local checkpoints."
)


def _load_eqnorm_local_checkpoint(factory, checkpoint_path: str, variant: str, **kwargs):
    """Run the upstream constructor with a private cache and private OS bindings."""

    constructor = factory.__init__ if isinstance(factory, type) else factory
    if (
        not isinstance(constructor, FunctionType)
        or constructor.__globals__.get("os") is not os
        or not {"os", "path", "expanduser"}.issubset(constructor.__code__.co_names)
        or (isinstance(factory, type) and factory.__new__ is not object.__new__)
    ):
        raise RuntimeError(_UNSUPPORTED_LOCAL_CHECKPOINT)

    cache = "~/.cache/eqnorm"
    upstream_checkpoint = f"{cache}/{variant}.pt"
    with TemporaryDirectory(prefix="vpmdk-eqnorm-") as directory:
        staged = str(Path(directory) / f"{variant}.pt")
        shutil.copyfile(checkpoint_path, staged)
        redirected = False

        def expanduser(path):
            nonlocal redirected
            if path == cache:
                return directory
            if path == upstream_checkpoint:
                redirected = True
                return staged
            raise RuntimeError(_UNSUPPORTED_LOCAL_CHECKPOINT)

        def check_directory(path, *, exist_ok=False):
            if path != directory:
                raise RuntimeError(_UNSUPPORTED_LOCAL_CHECKPOINT)
            os.makedirs(path, exist_ok=exist_ok)

        def check_checkpoint(path):
            if path != staged:
                raise RuntimeError(_UNSUPPORTED_LOCAL_CHECKPOINT)
            return os.path.isfile(path)

        # Keep the override in this invocation's globals. In particular, other
        # modules and threads retain the real os.path and HOME.
        local_os = SimpleNamespace(
            path=SimpleNamespace(expanduser=expanduser, exists=check_checkpoint),
            makedirs=check_directory,
        )
        initialize = FunctionType(
            constructor.__code__, {**constructor.__globals__, "os": local_os},
            constructor.__name__, constructor.__defaults__, constructor.__closure__,
        )
        initialize.__kwdefaults__ = constructor.__kwdefaults__
        if isinstance(factory, type):
            calculator = factory.__new__(factory)
            initialize(calculator, **kwargs)
        else:
            calculator = initialize(**kwargs)
        if not redirected:
            raise RuntimeError(_UNSUPPORTED_LOCAL_CHECKPOINT)
        return calculator


def _warn_about_legacy_eqnorm_cache(checkpoint_path: str) -> None:
    checkpoint = Path(checkpoint_path)
    if checkpoint.is_symlink() or any(checkpoint.parent.glob("*.vpmdk-backup-*")):
        print(
            f"Warning: an older VPMDK release may have left an altered Eqnorm cache at "
            f"{checkpoint.parent}. Remove the affected cache entries and download the official weights again."
        )


def _ensure_eqnorm_torch_safe_globals() -> None:
    """Allowlist globals needed by e3nn constants on PyTorch 2.6+."""

    try:
        import torch.serialization

        torch.serialization.add_safe_globals([slice])
    except Exception:
        pass


def _build_eqnorm_calculator(bcar_tags: Dict[str, str]):
    """Create the Eqnorm ASE calculator configured from BCAR tags."""

    root = _root()
    if root.EqnormCalculator is None:
        raise RuntimeError("Eqnorm calculator not available. Install eqnorm and dependencies.")

    model_reference = root._resolve_backend_model_reference(
        "EQNORM", bcar_tags.get("MODEL")
    )
    model_value = str(model_reference.value)
    device = root._resolve_device(bcar_tags.get("DEVICE")) or "cpu"
    compile_flag = False
    compile_value = bcar_tags.get("EQNORM_COMPILE")
    if compile_value is not None:
        compile_flag = root._coerce_bool_tag(compile_value, "EQNORM_COMPILE")

    root._ensure_eqnorm_torch_safe_globals()

    with _EQNORM_CREATION_LOCK:
        if model_reference.kind is root.ModelReferenceKind.LOCAL_PATH:
            variant = _resolve_eqnorm_variant(model_value, bcar_tags)
            return _load_eqnorm_local_checkpoint(
                root.EqnormCalculator, model_value, variant, model_name="eqnorm",
                model_variant=variant, device=device, compile=compile_flag,
            )
        spec, _ = root._ensure_eqnorm_named_model_checkpoint(model_value)
        variant = _resolve_eqnorm_variant(
            model_value,
            bcar_tags,
            named_variant=spec["model_variant"],
        )
        return root.EqnormCalculator(
            model_name="eqnorm",
            model_variant=variant,
            device=device,
            compile=compile_flag,
        )
