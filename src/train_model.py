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
from transformers import Trainer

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

def train_model(training_arguments: CustomTrainingArguments, model_arguments: ModelArguments, data_arguments: DataArguments, device: str = "cpu"):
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
    run_training_loop(trainer, training_arguments, original_model_dir_for_copy)
    run_eval_loop(trainer, training_arguments)

    print("Finetuning script finished.")