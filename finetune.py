from dataclasses import dataclass
from pathlib import Path

AUDIO_VOLUME_NAME = "audio"
CACHE_DIR = "/cache"
OUTPUT_DIR = "/output"
AUDIO_DIR = "/audio"
MODEL_DIR: str = "chatterbox"
PRE_TRAINED_MODEL_DOWNLOAD_DIR: str = "pretrained"

DEVICE: str = "cuda"

DATASET_NAME: str = "lyle-mlengineer/kenyan-celebs"
MODEL_NAME: str = "ResembleAI/chatterbox" 
MODEL_OUTPUT_NAME: str = "chatterbox-finetune"

LANGUAGE_CODE: str = "sw"
LANGUAGE_NAME: str = "Swahili"
MAX_TEXT_LEN: int = 256
MAX_SPEECH_LEN: int = 800
AUDIO_PROMPT_DURATION: float = 5.0

# --------------------------------------------------------------------------- Hub
# Set PUSH_TO_HUB to False to keep a run entirely local.
PUSH_TO_HUB: bool = True
HUB_REPO_ID: str = f"lyle-mlengineer/{MODEL_OUTPUT_NAME}"
HUB_PRIVATE: bool = False
HUB_AUTHORS: str = "Lyle ML Engineer"
HUB_CONTACT: str = "https://huggingface.co/lyle-mlengineer"
HUB_LICENSE: str = "apache-2.0"


def build_push_config(
    training_arguments,
    data_arguments,
) -> "HubPushConfig":
    """Build the Hub publishing configuration for this fine-tuning run."""
    from src.push_to_hub import HubPushConfig

    return HubPushConfig(
        repo_id=HUB_REPO_ID,
        private=HUB_PRIVATE,
        base_model=MODEL_NAME,
        model_name="Chatterbox Multilingual TTS - Swahili fine-tune",
        languages=(data_arguments.language,),
        language_name=LANGUAGE_NAME,
        datasets=(data_arguments.dataset_name,),
        license=HUB_LICENSE,
        authors=HUB_AUTHORS,
        contact=HUB_CONTACT,
        training_summary={
            "base_model": MODEL_NAME,
            "dataset": data_arguments.dataset_name,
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


def repair_checkpoint(checkpoint_dir: str = f"{OUTPUT_DIR}/{MODEL_DIR}", device: str = DEVICE) -> list[str]:
    """Add the frozen components missing from an existing checkpoint directory.

    Use this when a run trained before the components were rebuilt from the loaded model,
    so the checkpoint only contains ``t3_mtl23ls_v2.safetensors``. The base model is loaded
    once and the missing voice encoder, S3Gen, tokenizer and conditionals are written into
    ``checkpoint_dir`` without retraining.

    Returns:
        The component names that could not be produced.
    """
    from types import SimpleNamespace

    from src.schemas import ModelArguments
    from src.train_model_helpers import load_model, materialize_frozen_components

    output_dir = Path(checkpoint_dir)
    if not (output_dir / "t3_mtl23ls_v2.safetensors").exists():
        raise FileNotFoundError(f"No fine-tuned T3 weights in {output_dir}; train the model first.")

    download_args = SimpleNamespace(
        output_dir=str(output_dir),
        pre_trained_model_download_dir=PRE_TRAINED_MODEL_DOWNLOAD_DIR,
        cache_dir=CACHE_DIR,
    )
    model_arguments = ModelArguments(
        model_name_or_path=MODEL_NAME,
        local_model_dir=None,
        cache_dir=Path(CACHE_DIR),
    )

    chatterbox_model, original_model_dir_for_copy = load_model(model_arguments, download_args, device)
    missing = materialize_frozen_components(
        chatterbox_model, output_dir, original_model_dir_for_copy
    )
    if missing:
        print(f"Warning: still missing frozen components {missing}.")
    else:
        print(f"Checkpoint {output_dir} is complete.")
    return missing


def push_finetuned_model(checkpoint_dir: str = f"{OUTPUT_DIR}/{MODEL_DIR}") -> "HubPushResult":
    """Push an already trained checkpoint to the Hub without re-running training."""
    from src.push_to_hub import HubPushConfig, push_model_to_hub

    config = HubPushConfig(
        repo_id=HUB_REPO_ID,
        private=HUB_PRIVATE,
        base_model=MODEL_NAME,
        model_name="Chatterbox Multilingual TTS - Swahili fine-tune",
        languages=(LANGUAGE_CODE,),
        language_name=LANGUAGE_NAME,
        datasets=(DATASET_NAME,),
        license=HUB_LICENSE,
        authors=HUB_AUTHORS,
        contact=HUB_CONTACT,
    )
    result = push_model_to_hub(checkpoint_dir, config)
    print(f"Model published at {result.repo_url}")
    return result


def train():
    from src.train_model import train_model
    from src.schemas import CustomTrainingArguments, ModelArguments, DataArguments

    training_arguments = CustomTrainingArguments(
        output_dir=f"{OUTPUT_DIR}/{MODEL_DIR}",
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        num_train_epochs=1,
        # resume_from_checkpoint=f"{OUTPUT_DIR}/{MODEL_DIR}",
        resume_from_checkpoint=None,
        pre_trained_model_download_dir=f"{OUTPUT_DIR}/{PRE_TRAINED_MODEL_DOWNLOAD_DIR}",
        cache_dir=CACHE_DIR,
        learning_rate=5e-4,
        # Hub uploads are handled explicitly by src.push_to_hub after training, so the
        # Trainer-level push stays disabled to avoid a second, uncontrolled upload.
        push_to_hub=False,
    )

    model_arguments = ModelArguments(
        model_name_or_path=MODEL_NAME,
        local_model_dir=None,
        cache_dir=Path(CACHE_DIR),
    )

    data_arguments = DataArguments(
        language=LANGUAGE_CODE,
        dataset_name=DATASET_NAME,
        max_speech_len=MAX_SPEECH_LEN,
        max_text_len=MAX_TEXT_LEN,
        audio_prompt_duration=AUDIO_PROMPT_DURATION,
    )

    push_config = build_push_config(training_arguments, data_arguments) if PUSH_TO_HUB else None

    push_result = train_model(
        training_arguments=training_arguments,
        model_arguments=model_arguments,
        data_arguments=data_arguments,
        device="cpu",
        push_config=push_config,
    )
    if push_result is not None and not push_result.dry_run:
        print(f"View the published model card at {push_result.repo_url}")


if __name__ == "__main__":
    train()
