from schema import CustomTrainingArguments, ModelArguments, DataArguments, HubPushConfig, HubPushResult
from typing import Optional
import torch
from chatterbox.mtl_tts import ChatterboxMultilingualTTS
from chatterbox.models.s3tokenizer import S3_SR
from speech_dataset import create_speech_finetuning_datasets, get_speech_data_collator, SpeechDataCollator
from train_model_utils import load_model, create_callbacks, create_model_trainer, run_training_loop, run_eval_loop
from model_wrapper import T3ForFineTuning, get_model
from hf_hub_utils import push_finetuned_model
import os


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

    chatterbox_model = load_model(model_arguments, training_arguments, device)
    print("Model loaded successfully.")

    chatterbox_model, t3_model, chatterbox_t3_config_instance = prepare_models(chatterbox_model, model_arguments)
    print("Models prepared successfully.")

    train_hf_dataset, eval_hf_dataset = create_speech_finetuning_datasets(
        data_args=data_arguments, 
        train_args=training_arguments, 
        speech_tokenizer=chatterbox_model.s3gen.tokenizer,
        text_tokenizer=chatterbox_model.tokenizer,
        voice_encoder=chatterbox_model.ve,
        s3_sr=S3_SR,
        t3_config=chatterbox_t3_config_instance,
        device=device
    ) 

    collator: SpeechDataCollator = get_speech_data_collator(chatterbox_t3_config_instance)
    print("Data collator created successfully.")

    callbacks: list = create_callbacks(training_arguments)
    print("Callbacks created successfully.")

    model: T3ForFineTuning = get_model(t3_model, chatterbox_t3_config_instance)
    print("Model created successfully.")
    
    trainer: Trainer = create_model_trainer(model, train_hf_dataset, eval_hf_dataset, training_arguments, collator, callbacks)
    print("Trainer created successfully.")

    run_training_loop(trainer, training_arguments, chatterbox_model)
    eval_metrics = run_eval_loop(trainer, training_arguments)

    push_result: Optional[HubPushResult] = None
    if push_to_hub:
        push_result = push_finetuned_model(
            checkpoint_dir=training_arguments.finetuned_model_dir,
            repo_id="lyle-mlengineer/chatterbox-sw",
            hf_token=os.environ["HF_TOKEN"],
            base_model="ResembleAI/chatterbox",
            languages=("sw",),
            language_name="Swahili",
            datasets=("lyle-mlengineer/kenyan-celebs",),
            license="apache-2.0",
            authors="Lyle Okoth",
            contact="lyleokoth.mlengineer@gmail.com",
            model_name="Chatterbox Multilingual TTS - Swahili fine-tune",
            private=True,
        )

    print("Finetuning script finished.")
    return push_result
