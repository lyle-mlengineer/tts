from dataclasses import dataclass, field
from transformers import TrainingArguments
from typing import Any, Mapping, Optional
from pathlib import Path


@dataclass
class CustomTrainingArguments(TrainingArguments):
    early_stopping_patience: Optional[int] = field(
        default=None,
        metadata={
            "help": "Enable early stopping with specified patience. Default: None (disabled)."
        },
    )
    output_dir: str = field(default=None, metadata={"help": "Output directory."})
    pre_trained_model_download_dir: str = field(
        default=None, metadata={"help": "Pre-trained model download directory."}
    )
    finetuned_model_dir: str = field(default=None, metadata={"help": "Finetuned model directory."})
    cache_dir: str = field(default=None, metadata={"help": "Cache directory."})
    do_train: bool = field(
        default=True, metadata={"help": "Whether to train the model."}
    )
    do_eval: bool = field(
        default=True, metadata={"help": "Whether to evaluate the model."}
    )
    per_device_eval_batch_size: int = field(
        default=1, metadata={"help": "Batch size per GPU/TPU core/CPU for evaluation."}
    )
    per_device_train_batch_size: int = field(
        default=1, metadata={"help": "Batch size per GPU/TPU core/CPU for training."}
    )
    num_train_epochs: int = field(
        default=1, metadata={"help": "Total number of training epochs to perform."}
    )
    gradient_accumulation_steps: int = field(
        default=1,
        metadata={
            "help": "Number of updates steps to accumulate before performing a backward/update pass."
        },
    )
    learning_rate: float = field(
        default=5e-5, metadata={"help": "The initial learning rate for Adam."}
    )
    warmup_steps: int = field(
        default=100, metadata={"help": "Linear warmup over warmup_steps."}
    )
    max_steps: int = field(
        default=-1,
        metadata={
            "help": "If > 0: set total number of training steps to perform. Override num_train_epochs."
        },
    )
    logging_steps: int = field(
        default=10,
        metadata={"help": "Log every X updates steps."},
    )
    save_steps: int = field(
        default=100,
        metadata={"help": "Save checkpoint every X updates steps."},
    )
    save_strategy: str = field(
        default="steps",
        metadata={"help": "Strategy for saving checkpoints."},
    )
    eval_strategy: str = field(
        default="steps",
        metadata={"help": "Strategy for evaluation."},
    )
    save_total_limit: int = field(
        default=2,
        metadata={
            "help": "Limit the total amount of checkpoints, delete the older checkpoints in the output_dir, does not delete by default"
        },
    )
    fp16: bool = field(
        default=False, metadata={"help": "Whether to use 16-bit (mixed) precision (through NVIDIA apex) or 32-bit (normal) precision."}
    )
    push_to_hub: bool = field(
        default=False, metadata={"help": "Whether or not to push the model to the Hub."}
    )
    push_to_hub_token: str = field(
        default=None, metadata={"help": "The token to use to push to the Model Hub."}
    )
    push_to_hub_model_id: str = field(
        default=None, metadata={"help": "The model id to use to push to the Model Hub."}
    )

@dataclass
class ModelArguments:
    model_name_or_path: Optional[str] = field(
        default="ResembleAI/chatterbox",
        metadata={
            "help": "Path to pretrained model or model identifier from huggingface.co/models"
        },
    )
    local_model_dir: Optional[str] = field(
        default=None,
        metadata={
            "help": "Path to local directory containing ve.safetensors, t3_cfg.safetensors, etc. Overrides model_name_or_path for loading."
        },
    )
    cache_dir: Optional[str] = field(
        default=None,
        metadata={
            "help": "Where do you want to store the pretrained models downloaded from huggingface.co"
        },
    )
    freeze_voice_encoder: bool = field(
        default=True, metadata={"help": "Freeze the Voice Encoder."}
    )
    freeze_s3gen: bool = field(
        default=True,
        metadata={"help": "Freeze the S3Gen model (speech token to waveform)."},
    )


@dataclass
class DataArguments:
    language: Optional[str] = field(
        default="sw",
        metadata={"help": "State target language code: 'en' , 'tr' ..."},
    )
    dataset_name: Optional[str | list[str] | tuple[str, ...]] = field(
        default=(
            "lyle-mlengineer/kenyan-celebs",
            "lyle-mlengineer/whisper-finetune-dataset",
            "lyle-mlengineer/instagram-mixed-voices-dataset",
            "lyle-mlengineer/churchill-show-recordings-dataset",
        ),
        metadata={
            "help": "The name(s) of the dataset(s) to use (via the Hugging Face datasets library). "
            "Accepts a single dataset id or a list of ids, which are concatenated."
        },
    )
    train_split_name: str = field(
        default="train", metadata={"help": "The name of the training data set split."}
    )
    eval_split_name: Optional[str] = field(
        default="validation",
        metadata={"help": "The name of the evaluation data set split."},
    )
    text_column_name: str = field(
        default="text",
        metadata={"help": "The name of the text column in the HF dataset."},
    )
    audio_column_name: str = field(
        default="audio",
        metadata={"help": "The name of the audio column in the HF dataset."},
    )
    max_text_len: int = field(
        default=256,
        metadata={"help": "Maximum length of text tokens (including BOS/EOS)."},
    )
    max_speech_len: int = field(
        default=800,
        metadata={"help": "Maximum length of speech tokens (including BOS/EOS)."},
    )
    audio_prompt_duration: float = field(
        default=3.0,
        metadata={
            "help": "Duration of audio (from start) to use for T3 conditioning prompt tokens (in seconds)."
        },
    )
    eval_split_size: float = field(
        default=0.1,
        metadata={
            "help": "Fraction of data to use for evaluation if splitting manually. Not used if dataset_name provides eval split."
        },
    )
    preprocessing_num_workers: Optional[int] = field(
        default=None,
        metadata={"help": "The number of processes to use for the preprocessing."},
    )

@dataclass
class HubPushConfig:
    """Everything needed to publish one fine-tuned checkpoint."""

    repo_id: str
    token: Optional[str] = None
    private: bool = False
    commit_message: Optional[str] = None
    path_in_repo: str = "."
    base_model: str = "ResembleAI/chatterbox"
    model_name: str = "Sauti"
    language_name: Optional[str] = None
    languages: tuple[str, ...] = ("sw",)
    datasets: tuple[str, ...] = ()
    license: str = "apache-2.0"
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