from chatterbox.mtl_tts import ChatterboxMultilingualTTS
from huggingface_hub import snapshot_download
from pathlib import Path
from transformers import EarlyStoppingCallback, Trainer
import shutil
from safetensors.torch import save_file
from schema import ModelArguments, CustomTrainingArguments
from speech_dataset import SpeechFineTuningDataset, SpeechDataCollator
import os

MODEL_FILES = (
    "ve.pt",
    "t3_mtl23ls_v2.safetensors",
    "s3gen.pt",
    "grapheme_mtl_merged_expanded_v1.json",
    "conds.pt",
    "Cangjie5_TC.json"
)

allow_patterns=[
    "ve.pt",
    "t3_mtl23ls_v2.safetensors",
    "s3gen.pt",
    "grapheme_mtl_merged_expanded_v1.json",
    "conds.pt",
    "Cangjie5_TC.json",
]


def load_local_model(local_model_dir: str, device: str) -> ChatterboxMultilingualTTS:
    print(f"Loading model from local directory: {local_model_dir}")
    chatterbox_model = ChatterboxMultilingualTTS.from_local(local_model_dir, device)
    print("Local model loaded successfully.")

    return chatterbox_model

def download_model(repo_id: str, local_dir: str, device: str) -> ChatterboxMultilingualTTS:
    print(f"Downloading model from Hugging Face Hub: {repo_id}")
    model_dir = Path(local_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(
        snapshot_download(
            repo_id=repo_id,
            repo_type="model",
            revision="main",
            allow_patterns=[
                "ve.pt",
                "t3_mtl23ls_v2.safetensors",
                "s3gen.pt",
                "grapheme_mtl_merged_expanded_v1.json",
                "conds.pt",
                "Cangjie5_TC.json",
            ],
            token=os.getenv("HF_TOKEN", None),
            local_dir=str(model_dir)
        )
    )
    print(f"Model downloaded to {ckpt_dir}")
    print(os.listdir(str(ckpt_dir)))
    
    return ChatterboxMultilingualTTS.from_local(ckpt_dir, device)

def load_model(model_args: ModelArguments, training_args: CustomTrainingArguments, device: str) -> ChatterboxMultilingualTTS:
    if model_args.local_model_dir:
        return load_local_model(model_args.local_model_dir, device)
    else:
        return download_model(model_args.model_name_or_path, training_args.pre_trained_model_download_dir, device)

def create_callbacks(training_args: CustomTrainingArguments) -> list:
    print("Creating callbacks...")
    callbacks = []
    if (
        training_args.early_stopping_patience is not None
        and training_args.early_stopping_patience > 0
    ):
        callbacks.append(
            EarlyStoppingCallback(
                early_stopping_patience=training_args.early_stopping_patience
            )
        )
        print("EarlyStoppingCallback created successfully.")
    return callbacks

def create_model_trainer(
    chatterbox_model: ChatterboxMultilingualTTS, 
    train_dataset: SpeechFineTuningDataset, 
    eval_dataset: SpeechFineTuningDataset, 
    training_args: CustomTrainingArguments, 
    data_collator: SpeechDataCollator, 
    callbacks: list
) -> Trainer:
    print("Creating model trainer...")
    trainer = Trainer(
        model=chatterbox_model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        callbacks=callbacks if callbacks else None,
    )
    if training_args.label_names is None:
        trainer.label_names = ["lables"]
    print("Model trainer created successfully.")
    return trainer

MODEL_FILES = (
    "ve.pt",
    "s3gen.pt",
    "conds.pt",
    "grapheme_mtl_merged_expanded_v1.json",
    "Cangjie5_TC.json",
)
def save_trained_model(
    trainer: Trainer,
    training_args: CustomTrainingArguments,
    chatterbox_model: ChatterboxMultilingualTTS | None = None,
) -> None:
    print("Saving trained model...")
    print("Saving finetuned T3 model weights for ChatterboxTTS...")

    trainer.save_model("checkpoint")

    model = trainer.model
    t3 = model.t3

    pre_trained_dir = Path(training_args.pre_trained_model_download_dir)
    finetuned_model_dir = Path(training_args.finetuned_model_dir)

    finetuned_model_dir.mkdir(parents=True, exist_ok=True)

    output_t3_safetensor_path = finetuned_model_dir / "t3_mtl23ls_v2.safetensors"

    save_file(t3.state_dict(), output_t3_safetensor_path)
    shutil.copy(pre_trained_dir / "ve.pt", finetuned_model_dir / "ve.pt")
    shutil.copy(pre_trained_dir / "s3gen.pt", finetuned_model_dir / "s3gen.pt")
    shutil.copy(pre_trained_dir / "conds.pt", finetuned_model_dir / "conds.pt")
    shutil.copy(pre_trained_dir / "grapheme_mtl_merged_expanded_v1.json", finetuned_model_dir / "grapheme_mtl_merged_expanded_v1.json")
    shutil.copy(pre_trained_dir / "Cangjie5_TC.json", finetuned_model_dir / "Cangjie5_TC.json")
    print(f"Model files saved to {finetuned_model_dir}")
    print(f"Files in output directory: {os.listdir(str(finetuned_model_dir))}")


def run_training_loop(
    trainer: Trainer,
    training_args: CustomTrainingArguments, 
    chatterbox_model: ChatterboxMultilingualTTS | None = None,
) -> None:
    print("Running training loop...")
    print("Starting training loop...")
    train_result = trainer.train(
        resume_from_checkpoint=training_args.resume_from_checkpoint
    )
    save_trained_model(trainer, training_args, chatterbox_model)

    metrics = train_result.metrics
    trainer.log_metrics("train", metrics)
    trainer.save_metrics("train", metrics)
    trainer.save_state()

    print("Training loop completed successfully.")

def run_eval_loop(trainer: Trainer, training_args: CustomTrainingArguments) -> dict:
    print("Running evaluation loop...")
    if training_args.do_eval:
        print("Starting evaluation loop...")
        metrics = trainer.evaluate()
        trainer.log_metrics("eval", metrics)
        trainer.save_metrics("eval", metrics)
        print("Evaluation loop completed successfully.")
        return metrics
    print("Skipping evaluation loop.")
    return {}