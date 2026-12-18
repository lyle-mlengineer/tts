"""Publish fine-tuned Chatterbox TTS checkpoints to the Hugging Face Hub.

The checkpoint written by :func:`src.train_model_helpers.save_trained_model` is a flat
directory containing the fine-tuned T3 weights plus the frozen components of the base
model. :func:`push_model_to_hub` turns that directory into a self-contained model
repository: it validates the files, renders a model card, and uploads everything with a
single commit so the repository is never observable in a half-populated state.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

from src.model_card import (
    CHECKPOINT_FILES,
    DEFAULT_BASE_MODEL,
    DEFAULT_LICENSE,
    DEFAULT_MODEL_NAME,
    render_model_card,
    write_model_card,
)

#: Environment variables searched, in order, for a write-scoped Hugging Face token.
#: ``HF_TOKEN`` comes first so a notebook secret exported by Colab wins over a stale shell value.
TOKEN_ENV_VARS: tuple[str, ...] = (
    "HF_TOKEN",
    "HF_WRITE_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
)

#: Google Colab secret names searched, in order, when no token is in the environment.
#: Colab secrets are not environment variables, so they must be read through userdata.
COLAB_SECRET_KEYS: tuple[str, ...] = (
    "HF_TOKEN",
    "HF_WRITE_TOKEN",
)

#: Set this to read a Colab secret with a different name, e.g. ``COLAB_SECRET_NAME=my_token``.
COLAB_SECRET_NAME_ENV_VAR = "COLAB_SECRET_NAME"

#: Patterns that must never be uploaded: local Trainer bookkeeping and stray caches.
IGNORE_PATTERNS: tuple[str, ...] = (
    "checkpoint-*",
    "runs/*",
    "pretrained",
    "pretrained/*",
    "wandb/*",
    "*.log",
    "training_args.bin",
    "trainer_state.json",
    "optimizer.pt",
    "scheduler.pt",
    "rng_state.pth",
    "__pycache__/*",
    ".*",
)

#: Files without which the checkpoint cannot be loaded for inference.
REQUIRED_FILES: tuple[str, ...] = ("t3_mtl23ls_v2.safetensors",)


@dataclass
class HubPushConfig:
    """Everything needed to publish one fine-tuned checkpoint."""

    repo_id: str
    token: Optional[str] = None
    private: bool = False
    commit_message: Optional[str] = None
    path_in_repo: str = "."
    base_model: str = DEFAULT_BASE_MODEL
    model_name: str = DEFAULT_MODEL_NAME
    language_name: Optional[str] = None
    languages: tuple[str, ...] = ("sw",)
    datasets: tuple[str, ...] = ()
    license: str = DEFAULT_LICENSE
    authors: Optional[str] = None
    contact: Optional[str] = None
    generation_example: Optional[str] = None
    training_summary: Mapping[str, Any] = field(default_factory=dict)
    metrics: Mapping[str, Any] = field(default_factory=dict)
    benchmark_table: Optional[str] = None
    extra_sections: Mapping[str, str] = field(default_factory=dict)
    write_card: bool = True
    fail_on_missing_token: bool = True
    dry_run: bool = False


@dataclass
class HubPushResult:
    """Outcome of a push, returned to the caller for logging or further processing."""

    repo_id: str
    repo_url: str
    uploaded_files: tuple[str, ...]
    model_card_path: Optional[Path] = None
    commit_message: str = ""
    dry_run: bool = False


def _secret_candidates(keys: Optional[Iterable[str]] = None) -> list[str]:
    """Secret names to try, with ``$COLAB_SECRET_NAME`` first when it is set."""
    candidates: list[str] = []
    override = os.getenv(COLAB_SECRET_NAME_ENV_VAR)
    if override:
        candidates.append(override.strip())
    for key in keys if keys is not None else COLAB_SECRET_KEYS:
        if key not in candidates:
            candidates.append(key)
    return candidates


def _probe_colab_secret(keys: Optional[Iterable[str]] = None) -> tuple[Optional[str], str]:
    """Return ``(token, status)`` for the Colab secrets panel."""
    try:
        from google.colab import userdata  # type: ignore[import-not-found]
    except Exception as error:
        return None, f"not a Colab notebook ({type(error).__name__})"

    problems: list[str] = []
    for key in _secret_candidates(keys):
        try:
            value = userdata.get(key)
        except Exception as error:
            # Colab raises when a secret is absent, revoked, or not enabled for the notebook.
            problems.append(f"{key}: {error}")
            continue
        if value:
            return str(value).strip(), f"found secret {key}"
        problems.append(f"{key}: empty")
    return None, "; ".join(problems) or "no secret names configured"


def read_colab_secret(keys: Optional[Iterable[str]] = None) -> Optional[str]:
    """Return a Colab notebook secret, or ``None`` when not running in Colab.

    Colab keeps notebook secrets outside the environment, so they are only visible through
    the userdata helper::

        from google.colab import userdata
        userdata.get('HF_TOKEN')

    The secret must be added in the notebook's secrets panel *and* enabled for the
    notebook. Searched names, in order: ``$COLAB_SECRET_NAME`` when set, then ``HF_TOKEN``
    and ``HF_WRITE_TOKEN``.
    """
    return _probe_colab_secret(keys)[0]


def _probe_kaggle_secret(keys: Optional[Iterable[str]] = None) -> tuple[Optional[str], str]:
    """Return ``(token, status)`` for the Kaggle notebook secrets panel."""
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore[import-not-found]
    except Exception as error:
        return None, f"not a Kaggle notebook ({type(error).__name__})"

    problems: list[str] = []
    try:
        client = UserSecretsClient()
    except Exception as error:
        return None, f"secret client unavailable ({error})"
    for key in _secret_candidates(keys):
        try:
            value = client.get_secret(key)
        except Exception as error:
            problems.append(f"{key}: {error}")
            continue
        if value:
            return str(value).strip(), f"found secret {key}"
        problems.append(f"{key}: empty")
    return None, "; ".join(problems) or "no secret names configured"


def _probe_cached_hub_token() -> tuple[Optional[str], str]:
    """Return ``(token, status)`` for a token stored by ``huggingface-cli login``."""
    try:
        from huggingface_hub import get_token
    except Exception as error:
        return None, f"huggingface_hub unavailable ({type(error).__name__})"
    try:
        token = get_token()
    except Exception as error:
        return None, f"lookup failed ({error})"
    return (str(token).strip(), "found") if token else (None, "not logged in")


def token_sources() -> list[tuple[str, Optional[str], str]]:
    """Probe every token source and describe the outcome of each one.

    Returns:
        ``(source name, token or None, human readable status)`` tuples in resolution order.
    """
    sources: list[tuple[str, Optional[str], str]] = []
    for env_var in TOKEN_ENV_VARS:
        value = os.getenv(env_var)
        sources.append((f"environment {env_var}", value.strip() if value else None,
                        "set" if value else "not set"))

    colab_token, colab_status = _probe_colab_secret()
    sources.append(("Colab secret", colab_token, colab_status))

    kaggle_token, kaggle_status = _probe_kaggle_secret()
    sources.append(("Kaggle secret", kaggle_token, kaggle_status))

    cached_token, cached_status = _probe_cached_hub_token()
    sources.append(("cached huggingface_hub login", cached_token, cached_status))
    return sources


def describe_token_sources(verbose: bool = True) -> str:
    """Return a report of every token source, for logs and error messages."""
    lines = []
    for name, token, status in token_sources():
        if token:
            lines.append(f"  [{status}] {name}: {mask_token(token)}")
        else:
            lines.append(f"  [{status}] {name}: no token")
    report = "\n".join(lines)
    if verbose:
        print("Hugging Face token sources:\n" + report)
    return report


def mask_token(token: str) -> str:
    """Return a log-safe representation of a token."""
    token = token.strip()
    if len(token) <= 8:
        return "*" * len(token)
    return f"{token[:4]}...{token[-4:]}"


def resolve_hf_token(config: Optional[HubPushConfig] = None) -> Optional[str]:
    """Return a Hugging Face write token from the first source that has one.

    Resolution order:

    1. ``config.token`` (explicit argument)
    2. ``HF_TOKEN``, ``HF_WRITE_TOKEN``, ``HUGGING_FACE_HUB_TOKEN`` from the environment
    3. the ``HF_TOKEN`` / ``HF_WRITE_TOKEN`` secret of a Google Colab notebook
    4. the same secret names from the Kaggle notebook secrets panel
    5. a token stored by ``huggingface-cli login`` / ``notebook_login()``
    """
    if config is not None and config.token:
        return config.token.strip()
    for env_var in TOKEN_ENV_VARS:
        token = os.getenv(env_var)
        if token:
            return token.strip()
    for probe in (_probe_colab_secret, _probe_kaggle_secret, _probe_cached_hub_token):
        token, _status = probe()
        if token:
            return token
    return None


def export_hf_token_to_env() -> Optional[str]:
    """Mirror the resolved token into ``HF_TOKEN`` so ``huggingface_hub`` calls use it too.

    In Colab the secret is not an environment variable, and Chatterbox loads its base
    checkpoint with ``os.getenv("HF_TOKEN")``; exporting keeps both paths authenticated.
    """
    token = resolve_hf_token()
    if token:
        os.environ.setdefault("HF_TOKEN", token)
    return token


def _relative_files(model_dir: Path, ignore_patterns: Iterable[str]) -> tuple[str, ...]:
    """List the files that would be uploaded, skipping Trainer artefacts and caches."""
    import fnmatch

    patterns = tuple(ignore_patterns)
    selected: list[str] = []
    for path in sorted(model_dir.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(model_dir).as_posix()
        if any(fnmatch.fnmatch(relative, pattern) or fnmatch.fnmatch(path.name, pattern) for pattern in patterns):
            continue
        selected.append(relative)
    return tuple(selected)


def _default_commit_message(config: HubPushConfig) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    return config.commit_message or f"Upload fine-tuned Chatterbox TTS checkpoint ({stamp})"


def push_model_to_hub(
    model_dir: str | os.PathLike[str],
    config: Optional[HubPushConfig] = None,
    *,
    repo_id: Optional[str] = None,
    token: Optional[str] = None,
    private: Optional[bool] = None,
    metrics: Optional[Mapping[str, Any]] = None,
) -> HubPushResult:
    """Upload a fine-tuned checkpoint directory to the Hugging Face Hub.

    Args:
        model_dir: Local checkpoint directory produced by the training run.
        config: Push configuration. When omitted one is built from ``repo_id``.
        repo_id: Convenience override for ``config.repo_id``.
        token: Convenience override for ``config.token``; falls back to the environment
            and then to a Google Colab notebook secret named ``HF_TOKEN``.
        private: Convenience override for ``config.private``.
        metrics: Optional evaluation metrics folded into the generated model card.

    Returns:
        A :class:`HubPushResult` describing the repository and uploaded files.

    Raises:
        FileNotFoundError: If the checkpoint directory or the fine-tuned weights are missing.
        RuntimeError: If no Hugging Face token can be found and one is required.
    """
    if config is None:
        if not repo_id:
            raise ValueError("Either a HubPushConfig or a repo_id must be provided.")
        config = HubPushConfig(repo_id=repo_id)
    if repo_id:
        config.repo_id = repo_id
    if token:
        config.token = token
    if private is not None:
        config.private = private
    if metrics:
        config.metrics = dict(metrics)

    checkpoint_dir = Path(model_dir)
    if not checkpoint_dir.is_dir():
        raise FileNotFoundError(
            f"Checkpoint directory not found: {checkpoint_dir.resolve()}. Train the model first."
        )

    missing = [name for name in REQUIRED_FILES if not (checkpoint_dir / name).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing fine-tuned weights in {checkpoint_dir}: {missing}. "
            "Expected a directory produced by save_trained_model()."
        )

    absent_components = [
        name for name in CHECKPOINT_FILES if name not in REQUIRED_FILES and not (checkpoint_dir / name).exists()
    ]
    if absent_components:
        print(
            f"Warning: the checkpoint is missing frozen components {absent_components}. "
            "The repository will not be a drop-in replacement for the base model."
        )

    files = _relative_files(checkpoint_dir, IGNORE_PATTERNS)
    commit_message = _default_commit_message(config)

    resolved_token = resolve_hf_token(config)
    if resolved_token is not None:
        # Colab secrets are not environment variables; make the token available to any
        # huggingface_hub call made later in this process.
        os.environ.setdefault("HF_TOKEN", resolved_token)
    if resolved_token is None and not config.dry_run:
        report = describe_token_sources(verbose=False)
        message = (
            "No Hugging Face token found. In Colab add an 'HF_TOKEN' secret in the secrets "
            "panel and enable it for the notebook (Colab only exposes enabled secrets); "
            "elsewhere set one of "
            f"{', '.join(TOKEN_ENV_VARS)}, run `huggingface-cli login`, or pass "
            "token=... to push_model_to_hub().\nToken sources checked:\n" + report
        )
        if config.fail_on_missing_token:
            raise RuntimeError(message)
        print(f"Warning: {message} Skipping the upload.")
        return HubPushResult(
            repo_id=config.repo_id,
            repo_url=f"https://huggingface.co/{config.repo_id}",
            uploaded_files=files,
            commit_message=commit_message,
            dry_run=True,
        )

    model_card_path: Optional[Path] = None
    if config.write_card:
        card = render_model_card(
            config.repo_id,
            model_name=config.model_name,
            base_model=config.base_model,
            languages=config.languages,
            datasets=config.datasets,
            license=config.license,
            language_name=config.language_name,
            training_summary=config.training_summary,
            metrics=config.metrics,
            model_dir=checkpoint_dir,
            authors=config.authors,
            contact=config.contact,
            generation_example=config.generation_example,
            benchmark_table=config.benchmark_table,
            extra_sections=config.extra_sections,
        )
        model_card_path = write_model_card(checkpoint_dir, card)
        print(f"Model card written to {model_card_path}")

    repo_url = f"https://huggingface.co/{config.repo_id}"

    if config.dry_run:
        print(f"Dry run: would upload {len(files)} files to {repo_url}")
        for name in files:
            print(f"  - {name}")
        return HubPushResult(
            repo_id=config.repo_id,
            repo_url=repo_url,
            uploaded_files=files,
            model_card_path=model_card_path,
            commit_message=commit_message,
            dry_run=True,
        )

    from huggingface_hub import create_repo, upload_folder

    print(f"Creating (or reusing) Hugging Face model repository: {config.repo_id}")
    create_repo(
        repo_id=config.repo_id,
        repo_type="model",
        private=config.private,
        exist_ok=True,
        token=resolved_token,
    )
    print(f"Repository ready: {repo_url}")

    print(f"Uploading {len(files)} files to {repo_url} ...")
    upload_folder(
        repo_id=config.repo_id,
        repo_type="model",
        folder_path=str(checkpoint_dir),
        path_in_repo=config.path_in_repo,
        commit_message=commit_message,
        ignore_patterns=list(IGNORE_PATTERNS),
        token=resolved_token,
    )
    print(f"Uploaded fine-tuned Chatterbox TTS checkpoint to {repo_url}")

    return HubPushResult(
        repo_id=config.repo_id,
        repo_url=repo_url,
        uploaded_files=files,
        model_card_path=model_card_path,
        commit_message=commit_message,
    )
