"""Model card (README.md) generation for fine-tuned Chatterbox TTS checkpoints.

The generated document is written into the checkpoint directory and uploaded to the
Hugging Face Hub together with the weights, where it renders as the model card.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Mapping, Optional

DEFAULT_MODEL_NAME = "Chatterbox Multilingual TTS - Swahili fine-tune"
DEFAULT_BASE_MODEL = "ResembleAI/chatterbox"
DEFAULT_LICENSE = "apache-2.0"

#: Files that make up an inference-ready Chatterbox checkpoint, in upload order.
CHECKPOINT_FILES: tuple[str, ...] = (
    "t3_mtl23ls_v2.safetensors",
    "ve.pt",
    "s3gen.pt",
    "grapheme_mtl_merged_expanded_v1.json",
    "conds.pt",
    "Cangjie5_TC.json",
)


def _yaml_list(values: Iterable[str], indent: str = "  ") -> str:
    return "\n".join(f"{indent}- {value}" for value in values)


def _describe_size(num_bytes: Optional[int]) -> str:
    if not num_bytes:
        return "-"
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024
    return "-"


def _file_table(model_dir: Optional[Path]) -> str:
    if model_dir is None or not model_dir.is_dir():
        return ""
    rows = []
    for name in CHECKPOINT_FILES:
        path = model_dir / name
        if path.exists():
            rows.append(f"| `{name}` | {_describe_size(path.stat().st_size)} |")
    if not rows:
        return ""
    header = "| File | Size |\n| --- | --- |\n"
    return header + "\n".join(rows)


def render_model_card(
    model_id: str,
    *,
    model_name: str = DEFAULT_MODEL_NAME,
    base_model: str = DEFAULT_BASE_MODEL,
    languages: Iterable[str] = ("sw",),
    datasets: Iterable[str] = (),
    license: str = DEFAULT_LICENSE,
    language_name: Optional[str] = None,
    training_summary: Optional[Mapping[str, object]] = None,
    metrics: Optional[Mapping[str, object]] = None,
    model_dir: Optional[Path] = None,
    authors: Optional[str] = None,
    contact: Optional[str] = None,
    generation_example: Optional[str] = None,
    benchmark_table: Optional[str] = None,
    extra_sections: Optional[Mapping[str, str]] = None,
) -> str:
    """Render a Hugging Face model card for a fine-tuned Chatterbox checkpoint.

    Args:
        model_id: Hub repository id, e.g. ``"lyle-mlengineer/chatterbox-finetune"``.
        model_name: Human readable model name used in the title.
        base_model: Hub id of the checkpoint that was fine-tuned.
        languages: ISO-639-1 language codes covered by the model.
        datasets: Hub ids (or names) of the training data.
        license: SPDX license identifier for the YAML header.
        language_name: Display name of the target language, e.g. ``"Swahili"``.
        training_summary: Free-form training hyperparameters rendered as a table.
        metrics: Optional evaluation metrics rendered as a table.
        model_dir: Local checkpoint directory, used to list the uploaded files.
        authors: Team or person responsible for the fine-tune.
        contact: Contact address or URL.
        generation_example: Text sample used in the usage snippet.
        benchmark_table: Optional pre-formatted markdown table.
        extra_sections: Additional ``heading -> markdown body`` sections.

    Returns:
        The complete model card as a markdown string.
    """
    languages = tuple(languages)
    datasets = tuple(datasets)
    training_summary = dict(training_summary or {})
    metrics = dict(metrics or {})
    language_name = language_name or (languages[0] if languages else "unspecified")
    generation_example = generation_example or "Habari yako, hii ni sauti iliyofunzwa kwa data ya Kiswahili."
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    version = str(training_summary.get("model_version", "1.0.0"))
    dataset_section = ", ".join(f"`{name}`" for name in datasets) if datasets else "not disclosed"

    lines: list[str] = []

    # ------------------------------------------------------------------ header
    lines.append("---")
    lines.append("language:")
    lines.append(_yaml_list(languages))
    lines.append(f"license: {license}")
    lines.append("library_name: chatterbox")
    lines.append(f"base_model: {base_model}")
    lines.append("pipeline_tag: text-to-speech")
    if datasets:
        lines.append("datasets:")
        lines.append(_yaml_list(datasets))
    lines.append("tags:")
    lines.append(
        _yaml_list(
            [
                "text-to-speech",
                "tts",
                "chatterbox",
                "speech-synthesis",
                "fine-tuned",
                language_name.lower().replace(" ", "-"),
            ]
        )
    )
    lines.append("---")
    lines.append("")

    # --------------------------------------------------------------- overview
    lines.append(f"# {model_name}")
    lines.append("")
    lines.append(
        f"`{model_id}` is a fine-tune of [{base_model}](https://huggingface.co/{base_model}) "
        f"specialised for **{language_name}** (`{languages[0] if languages else 'und'}`) speech synthesis. "
        "The released checkpoint updates the text-to-speech transformer (T3) of the multilingual "
        "Chatterbox architecture while keeping the voice encoder and the speech-to-waveform decoder "
        "from the base model. The result is a zero-shot voice-cloning TTS model with improved "
        "pronunciation, rhythm and naturalness on the target language. "
    )
    lines.append("")
    lines.append("| | |")
    lines.append("| --- | --- |")
    lines.append(f"| **Model ID** | `{model_id}` |")
    lines.append(f"| **Base model** | `{base_model}` |")
    lines.append(f"| **Language** | {language_name} (`{', '.join(languages)}`) |")
    lines.append(f"| **Training data** | {dataset_section} |")
    lines.append(f"| **Model version** | {version} |")
    lines.append(f"| **Release date** | {today} |")
    lines.append(f"| **License** | {license} |")
    if authors:
        lines.append(f"| **Maintainer** | {authors} |")
    lines.append("")

    # ------------------------------------------------------------ architecture
    lines.append("## Model Details")
    lines.append("")
    lines.append(
        "Chatterbox is an autoregressive, zero-shot text-to-speech system built from three components:"
    )
    lines.append("")
    lines.append(
        "- **T3 (Text-to-Token Transformer)** — autoregressive transformer that maps text tokens plus a "
        "speech prompt to discrete speech tokens. This is the only component trained in this release."
    )
    lines.append(
        "- **Voice Encoder (VE)** — produces a speaker embedding from a short reference waveform."
    )
    lines.append(
        "- **S3Gen** — flow-matching decoder that converts speech tokens into a 24 kHz waveform."
    )
    lines.append("")
    lines.append(
        "The base weights were frozen for VE and S3Gen, so the fine-tune keeps the timbre fidelity of "
        "the original model and only specialises the text-to-token mapping for the target language."
    )
    lines.append("")

    # ----------------------------------------------------------- intended uses
    lines.append("## Intended Uses")
    lines.append("")
    lines.append("### Direct use")
    lines.append("")
    lines.append(
        f"- Speech synthesis in {language_name} for narration, accessibility reading, and voice-over prototyping."
    )
    lines.append(
        "- Zero-shot voice cloning from a short (roughly 5–10 second) clean reference recording of a "
        "consenting speaker."
    )
    lines.append("- Research on low-resource-language speech synthesis and speech-token language modelling.")
    lines.append("")
    lines.append("### Downstream use")
    lines.append("")
    lines.append(
        "- Fine-tuning further on additional speakers or domains, or before distillation or quantisation "
        "for on-device inference."
    )
    lines.append("")
    lines.append("### Out-of-scope use")
    lines.append("")
    lines.append(
        "- Impersonating a real person, or cloning a voice without the speaker's explicit, informed consent."
    )
    lines.append(
        "- Deploying synthetic speech as if it were a genuine recording of a person (fraud, disinformation, "
        "harassment, or evading speaker verification)."
    )
    lines.append("- Clinical, legal, or safety-critical communication where synthesis errors carry real risk.")
    lines.append("")

    # --------------------------------------------------------------- training
    lines.append("## Training Details")
    lines.append("")
    lines.append("### Training data")
    lines.append("")
    if datasets:
        lines.append(
            f"The model was fine-tuned on {dataset_section}, restricted to clips in {language_name}. "
            "Each training example pairs a transcript with its audio; a short segment of the same clip is "
            "used as the T3 conditioning prompt so the model learns to speak in the voice of the prompt "
            "rather than memorising a fixed speaker."
        )
    else:
        lines.append("The fine-tuning dataset is not disclosed.")
    lines.append("")
    lines.append("### Preprocessing")
    lines.append("")
    lines.append(
        "- Audio resampled to the Chatterbox sample rate; speech tokens extracted with the frozen "
        "S3 tokenizer, text tokenised with the multilingual tokenizer (`grapheme_mtl_merged_expanded_v1.json`)."
    )
    lines.append(
        "- Transcripts and speech tokens truncated to a fixed maximum length so that batches stay "
        "memory-bounded, with the conditioning prompt carved out of the same utterance."
    )
    lines.append("")
    if training_summary:
        lines.append("### Hyperparameters")
        lines.append("")
        lines.append("| Parameter | Value |")
        lines.append("| --- | --- |")
        for key, value in training_summary.items():
            if value is None:
                continue
            label = str(key).replace("_", " ").capitalize()
            lines.append(f"| {label} | `{value}` |")
        lines.append("")
        lines.append("### Framework")
        lines.append("")
        lines.append(
            "- Trained with Hugging Face `transformers` `Trainer`, PyTorch, and `safetensors`; "
            "orchestrated as a short-lived GPU job on Modal."
        )
        lines.append("")
    if metrics:
        lines.append("### Evaluation")
        lines.append("")
        lines.append("| Metric | Value |")
        lines.append("| --- | --- |")
        for key, value in metrics.items():
            lines.append(f"| {str(key).replace('_', ' ').capitalize()} | `{value}` |")
        lines.append("")
        lines.append(
            "Hold-out evaluation loss is reported for the validation split of the training data. "
            "Automatic metrics on speech synthesis are an imperfect proxy for perceived quality; "
            "listening tests are recommended before deployment."
        )
        lines.append("")
    if benchmark_table:
        lines.append(benchmark_table.rstrip())
        lines.append("")

    # ------------------------------------------------------------- limitations
    lines.append("## Bias, Risks, and Limitations")
    lines.append("")
    lines.append(
        f"- **Language coverage.** The fine-tune is specialised for {language_name}; code-switching and "
        "other languages fall back to behaviour inherited from the base model and can degrade."
    )
    lines.append(
        "- **Data coverage.** Speaker variety, recording conditions, and vocabulary are limited to the "
        "fine-tuning data, so unusual names, numbers, and domain terms may be mispronounced."
    )
    lines.append(
        "- **Voice cloning risk.** Like the base model, this checkpoint can reproduce a target voice from a "
        "short prompt; misuse for impersonation is possible and must be mitigated by consent, disclosure, "
        "and provenance watermarking."
    )
    lines.append(
        "- **Synthesis artefacts.** Long utterances can drift in prosody, contain clicks or breaths, and "
        "occasionally hallucinate words."
    )
    lines.append(
        "- **Not a factual source.** Generated audio may state things that are false; it must not be "
        "presented as recorded speech."
    )
    lines.append("")

    # ------------------------------------------------------------------ usage
    lines.append("## How to Use")
    lines.append("")
    lines.append("### Installation")
    lines.append("")
    lines.append("```bash")
    lines.append("pip install torch torchaudio safetensors huggingface_hub resemble-perth s3tokenizer conformer")
    lines.append("```")
    lines.append("")
    lines.append(
        "The inference snippet below uses the vendored Chatterbox implementation from the "
        "fine-tuning repository (`src/chatterbox`); add that directory to `PYTHONPATH` or clone the "
        "repository next to your script."
    )
    lines.append("")
    lines.append("### Inference")
    lines.append("")
    lines.append("```python")
    lines.append("from huggingface_hub import snapshot_download")
    lines.append("from src.chatterbox.mtl_tts import ChatterboxMultilingualTTS")
    lines.append("")
    lines.append(f'checkpoint_dir = snapshot_download(repo_id="{model_id}")')
    lines.append("# from_checkpoint expects a directory path with a trailing separator")
    lines.append('model = ChatterboxMultilingualTTS.from_checkpoint(checkpoint_dir + "/", "cuda")')
    lines.append("")
    lines.append(f'transcript = "{generation_example}"')
    lines.append("wav = model.generate(")
    lines.append("    transcript,")
    lines.append(f'    language_id="{languages[0] if languages else "en"}",')
    lines.append('    audio_prompt_path="reference_speaker.wav",  # optional, ~5-10s of clean speech')
    lines.append(")")
    lines.append("")
    lines.append("import torchaudio")
    lines.append('torchaudio.save("output.wav", wav, model.sr)')
    lines.append("```")
    lines.append("")
    lines.append(
        "Omit `audio_prompt_path` to let the model pick a voice from its conditioning prompt, "
        "or pass a different reference clip per request for multi-speaker use."
    )
    lines.append("")

    # ------------------------------------------------------------------ files
    file_table = _file_table(model_dir)
    if file_table:
        lines.append("## Files")
        lines.append("")
        lines.append(
            "The repository is a drop-in replacement for the base checkpoint directory:"
        )
        lines.append("")
        lines.append(file_table)
        lines.append("")
        lines.append(
            "`t3_mtl23ls_v2.safetensors` holds the fine-tuned weights; the remaining files are the "
            "frozen components required to build a complete inference pipeline."
        )
        lines.append("")

    # ------------------------------------------------------- extra + citation
    for heading, body in (extra_sections or {}).items():
        lines.append(f"## {heading}")
        lines.append("")
        lines.append(body.rstrip())
        lines.append("")

    lines.append("## Citation")
    lines.append("")
    lines.append("```bibtex")
    lines.append("@misc{" + model_id.replace("/", "_").replace("-", "_") + f"_{today.replace('-', '')},")
    lines.append(f"  title        = {{{model_name}}},")
    base_name = base_model.split("/")[-1]
    lines.append(f"  author       = {{{authors or model_id.split('/')[0]}}},")
    lines.append(f"  year         = {{{today[:4]}}},")
    lines.append(f"  howpublished = {{Hugging Face Hub: {model_id}}},")
    lines.append(f"  note         = {{Fine-tuned from {base_name}}}")
    lines.append("}")
    lines.append("```")
    lines.append("")

    lines.append("## License")
    lines.append("")
    lines.append(
        f"Released under the `{license}` license, inherited from the base checkpoint "
        f"[{base_model}](https://huggingface.co/{base_model}). Users are responsible for ensuring that "
        "their use complies with the license and with local law on synthetic media and voice rights."
    )
    if contact:
        lines.append("")
        lines.append(f"Questions and takedown requests: {contact}")
    lines.append("")

    return "\n".join(lines)


def write_model_card(model_dir: str | os.PathLike[str], content: str, *, filename: str = "README.md", overwrite: bool = True) -> Path:
    """Write ``content`` as the model card of the checkpoint in ``model_dir``."""
    card_path = Path(model_dir) / filename
    if card_path.exists() and not overwrite:
        return card_path
    card_path.parent.mkdir(parents=True, exist_ok=True)
    card_path.write_text(content, encoding="utf-8")
    return card_path
