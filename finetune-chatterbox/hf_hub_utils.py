from schema import HubPushConfig, HubPushResult
import os
from typing import Optional, Mapping, Any
from huggingface_hub import create_repo, upload_folder
from pathlib import Path
from model_card import render_model_card, write_model_card
from datetime import datetime, timezone

MODEL_FILES = (
    "ve.pt",
    "t3_mtl23ls_v2.safetensors",
    "s3gen.pt",
    "grapheme_mtl_merged_expanded_v1.json",
    "conds.pt",
    "Cangjie5_TC.json"
)

PUSH_TO_HUB: bool = True
HUB_REPO_ID: str = "lyle-mlengineer/sauti"
HUB_PRIVATE: bool = True
HUB_AUTHORS: str = "Lyle ML Engineer"
HUB_CONTACT: str = "https://huggingface.co/lyle-mlengineer"
HUB_LICENSE: str = "apache-2.0"

MODEL_NAME: str = "Sauti"
LANGUAGE_NAME: str = "Swahili"
DEVICE: str = "cpu"

def build_push_config(
    training_arguments,
    data_arguments,
) -> "HubPushConfig":
    """Build the Hub publishing configuration for this fine-tuning run."""

    dataset_names = data_arguments.dataset_name
    if isinstance(dataset_names, str):
        dataset_names = (dataset_names,)

    return HubPushConfig(
        repo_id=HUB_REPO_ID,
        token=os.getenv("HF_TOKEN"),
        private=HUB_PRIVATE,
        base_model=os.getenv("MODEL_NAME", "ResembleAI/chatterbox"),
        model_name="Chatterbox Multilingual TTS - Swahili fine-tune",
        languages=(data_arguments.language,),
        language_name=LANGUAGE_NAME,
        datasets=tuple(dataset_names),
        license=HUB_LICENSE,
        authors=HUB_AUTHORS,
        contact=HUB_CONTACT,
        training_summary={
            "base_model": MODEL_NAME,
            "dataset": ", ".join(dataset_names),
            "language": f"{LANGUAGE_NAME} ({data_arguments.language})",
            "epochs": training_arguments.num_train_epochs,
            "train_batch_size": training_arguments.per_device_train_batch_size,
            "gradient_accumulation_steps": training_arguments.gradient_accumulation_steps,
            "learning_rate": training_arguments.learning_rate,
            "warmup_steps": training_arguments.warmup_steps,
            "max_steps": training_arguments.max_steps,
            "max_text_len": data_arguments.max_text_len,
            "max_speech_len": data_arguments.max_speech_len,
            "audio_prompt_duration": data_arguments.audio_prompt_duration,
            "precision": "fp16" if training_arguments.fp16 else "fp32",
            "device": DEVICE,
        },
    )

def _default_commit_message(config: HubPushConfig) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    return config.commit_message or f"Upload fine-tuned Chatterbox TTS checkpoint ({stamp})"

def push_model_to_hub(
    model_dir: str | os.PathLike[str],
    config: Optional[HubPushConfig] = None,
    *,
    repo_id: Optional[str] = None,
    token: Optional[str] = None,
    private: Optional[bool] = True,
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

    missing = [name for name in MODEL_FILES if not (checkpoint_dir / name).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing fine-tuned weights in {checkpoint_dir}: {missing}. "
            "Expected a directory produced by save_trained_model()."
        )

    commit_message = _default_commit_message(config)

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

    files = sorted(
        str(p.relative_to(checkpoint_dir)).replace("\\", "/")
        for p in checkpoint_dir.rglob("*")
        if p.is_file()
    )

    repo_url = f"https://huggingface.co/{config.repo_id}"

    print(f"Creating (or reusing) Hugging Face model repository: {config.repo_id}")
    create_repo(
        repo_id=config.repo_id,
        repo_type="model",
        private=config.private,
        exist_ok=True,
        token=config.token,
    )
    print(f"Repository ready: {repo_url}")

    print(f"Uploading {len(files)} files to {repo_url} ...")
    upload_folder(
        repo_id=config.repo_id,
        repo_type="model",
        folder_path=str(checkpoint_dir),
        path_in_repo=config.path_in_repo,
        commit_message=commit_message,
        token=config.token,
    )
    print(f"Uploaded fine-tuned Chatterbox TTS checkpoint to {repo_url}")

    return HubPushResult(
        repo_id=config.repo_id,
        repo_url=repo_url,
        uploaded_files=tuple(files),
        model_card_path=model_card_path,
        commit_message=commit_message,
    )

def push_finetuned_model(
    checkpoint_dir: str,
    repo_id: str,
    hf_token: str,
    base_model: str,
    languages: tuple[str],
    language_name: str,
    datasets: tuple[str],
    license: str,
    authors: str,
    contact: str,
    model_name: str = "Chatterbox Multilingual TTS - Swahili fine-tune",
    private: bool = True,
) -> HubPushResult:
    """Push an already trained checkpoint to the Hub without re-running training."""

    config = HubPushConfig(
        repo_id=repo_id,
        token=hf_token,
        private=private,
        base_model=base_model,
        model_name=model_name,
        languages=languages,
        language_name=language_name,
        datasets=datasets,
        license=license,
        authors=authors,
        contact=contact,
    )
    result = push_model_to_hub(checkpoint_dir, config)
    print(f"Model published at {result.repo_url}")
    return result