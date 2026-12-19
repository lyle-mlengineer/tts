from src.schemas import CustomTrainingArguments, ModelArguments, DataArguments
import json
from pathlib import Path
import os
from src.train_model_helpers import load_model
import torch
from src.speech_dataset import create_speech_finetuning_datasets, get_speech_data_collator, SpeechDataCollator
from src.chatterbox.mtl_tts import ChatterboxMultilingualTTS
from src.model_wrapper import get_model, T3ForFineTuning
from src.train_model_helpers import create_callbacks, create_model_trainer, run_training_loop, run_eval_loop
from src.push_to_hub import HubPushConfig, HubPushResult, push_model_to_hub
from transformers import Trainer
from typing import Optional
from hf_hub_utils import push_finetuned_model

def freeze_parameters(module: torch.nn.Module):
    for param in module.parameters():
        param.requires_grad = False

def prepare_models(chatterbox_model: ChatterboxMultilingualTTS, model_arguments: ModelArguments):
    t3_model = chatterbox_model.t3
    chatterbox_t3_config_instance = t3_model.hp
    if model_arguments.freeze_voice_encoder:
        print("Freezing voice encoder...")
        freeze_parameters(chatterbox_model.ve)
        print("Voice Encoder frozen.")
    if model_arguments.freeze_s3gen:
        print("Freezing S3Gen model...")
        freeze_parameters(chatterbox_model.s3gen)
        print("S3Gen model frozen.")
    print("Setting T3 model to trainable...")
    for param in t3_model.parameters():
        param.requires_grad = True
    print("T3 model set to trainable.")
    return chatterbox_model, t3_model, chatterbox_t3_config_instance

#: Trainer timings that carry no information about model quality.
_NON_QUALITY_METRICS = frozenset(
    {"eval_runtime", "eval_samples_per_second", "eval_steps_per_second", "epoch"}
)


def _card_metrics(metrics: Optional[dict]) -> dict:
    """Keep quality metrics from the evaluation loop and round them for the model card."""
    if not metrics:
        return {}
    selected = {}
    for key, value in metrics.items():
        if key in _NON_QUALITY_METRICS:
            continue
        selected[key] = round(value, 4) if isinstance(value, float) else value
    return selected


def train_model(
    training_arguments: CustomTrainingArguments,
    model_arguments: ModelArguments,
    data_arguments: DataArguments,
    device: str = "cpu",
    push_to_hub: bool = True
) -> Optional[HubPushResult]:
    """Fine-tune Chatterbox TTS and, when ``push_config`` is set, publish the result to the Hub.

    Args:
        training_arguments: Trainer arguments (output_dir, batch sizes, learning rate, ...).
        model_arguments: Which base checkpoint to load and which components to freeze.
        data_arguments: Language, dataset, and preprocessing limits.
        device: Torch device string used for the fine-tuning run.
        push_config: Optional Hub publishing configuration. When provided, the trained
            checkpoint is uploaded with a generated model card once training and
            evaluation finish.

    Returns:
        The :class:`HubPushResult` when a push was requested, otherwise ``None``.
    """
    print(f"The training arguments are: {training_arguments}")
    print(f"The model arguments are: {model_arguments}")
    print(f"The data arguments are: {data_arguments}")

    print(f"The device is: {device}")

    print("Loading ChatterboxTTS model...")

    chatterbox_model, original_model_dir_for_copy = load_model(model_arguments, training_arguments, device)
    print(f"Copy path is: {original_model_dir_for_copy}")
    print("Model loaded successfully.")

    chatterbox_model, t3_model, chatterbox_t3_config_instance = prepare_models(chatterbox_model, model_arguments)

    train_hf_dataset, eval_hf_dataset = create_speech_finetuning_datasets(data_arguments, training_arguments, chatterbox_model, chatterbox_t3_config_instance, device)
    collator: SpeechDataCollator = get_speech_data_collator(chatterbox_t3_config_instance)

    callbacks: list = create_callbacks(training_arguments)

    model: T3ForFineTuning = get_model(t3_model, chatterbox_t3_config_instance)
    trainer: Trainer = create_model_trainer(model, train_hf_dataset, eval_hf_dataset, training_arguments, collator, callbacks)
    
    original_model_dir_for_copy: Path = Path(original_model_dir_for_copy)
    run_training_loop(trainer, training_arguments, original_model_dir_for_copy, chatterbox_model)
    eval_metrics = run_eval_loop(trainer, training_arguments)

    push_result: Optional[HubPushResult] = None
    if push_to_hub:
        push_result = push_finetuned_model(
            checkpoint_dir=training_arguments.output_dir,
            repo_id="lyle-mlengineer/chatterbox-sw",
            hf_token=os.environ["HF_TOKEN"],
            base_model="ResembleAI/chatterbox",
            languages=("sw",),
            language_name="Swahili",
            datasets=("lyle-mlengineer/kenyan-celebs",),
            license="apache-2.0",
            authors="Lyle M.",
            contact="lyle.m@outlook.com",
            model_name="Chatterbox Multilingual TTS - Swahili fine-tune",
            private=True,
        )

    print("Finetuning script finished.")
    return push_result