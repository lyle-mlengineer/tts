# Chatterbox TTS Fine-Tuning

Fine-tuning pipeline for [Chatterbox Multilingual TTS](https://huggingface.co/ResembleAI/chatterbox),
built for low-resource languages and speaker-specific voices. The current configuration
produces a **Swahili** checkpoint trained on
[`lyle-mlengineer/kenyan-celebs`](https://huggingface.co/datasets/lyle-mlengineer/kenyan-celebs)
and publishes it to the Hugging Face Hub as
[`lyle-mlengineer/chatterbox-finetune`](https://huggingface.co/lyle-mlengineer/chatterbox-finetune).

Only the T3 text-to-token transformer is trained; the voice encoder and the S3Gen
speech-to-waveform decoder stay frozen, which keeps runs short and preserves the timbre
fidelity of the base model.

## Repository layout

```
finetune.py               Entry point: training arguments + Hub publishing configuration
deploy.py                 Modal app that serves the fine-tuned model as a POST /api endpoint
test_model.py             Local smoke test for a trained checkpoint
src/
  schemas.py              Dataclasses: CustomTrainingArguments, ModelArguments, DataArguments
  train_model.py          Orchestrates loading, training, evaluation and the Hub push
  train_model_helpers.py  Checkpoint download, Trainer construction, checkpoint writing
  speech_dataset.py       Dataset preprocessing, tokenisation and the data collator
  model_wrapper.py        T3 wrapper used by the Trainer
  push_to_hub.py          Hub upload: validation, file selection, tagging a release
  model_card.py           Model card (README.md) generation for the published model
  chatterbox/             Vendored Chatterbox inference code (T3, S3Gen, VE, tokenizers)
requirements.txt          Python dependencies
prompt_wavs/              Reference clips for voice-conditioned generation
```

## Setup

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
pip install torch torchaudio transformers datasets safetensors huggingface_hub
```

Training and serving are designed to run on a GPU host. The reference setup uses
[Modal](https://modal.com) volumes for the HF cache, the dataset audio and the checkpoint
directory (`/cache`, `/audio`, `/output`), but the code runs on any machine with a writable
output directory.

## Training

```bash
python finetune.py
```

`finetune.py` holds the experiment knobs:

| Constant | Purpose |
| --- | --- |
| `DATASET_NAME` | Hugging Face dataset with `text` and `audio` columns |
| `MODEL_NAME` | Base checkpoint to fine-tune |
| `LANGUAGE_CODE` | Target language passed to the T3 model (`sw`) |
| `MAX_TEXT_LEN`, `MAX_SPEECH_LEN` | Truncation limits for text and speech tokens |
| `AUDIO_PROMPT_DURATION` | Seconds of the utterance used as the T3 conditioning prompt |
| `PUSH_TO_HUB` | Publish the trained checkpoint at the end of the run |
| `HUB_REPO_ID` | Target model repository |

Training writes a flat checkpoint directory:

```
/output/chatterbox/
  t3_mtl23ls_v2.safetensors   fine-tuned T3 weights
  ve.safetensors              frozen voice encoder
  s3gen.safetensors           frozen speech-to-waveform decoder
  mtl_tokenizer.json          multilingual text tokenizer
  conds.pt                    default conditioning tensors
```

`save_trained_model()` guarantees that directory is complete: each frozen component is
copied from the pretrained download when the file name matches, and otherwise rebuilt from
the loaded model (`ve.state_dict()`, `s3gen.state_dict()`, `tokenizer.tokenizer.save()`,
`Conditionals.save()`). Torch pickles are never renamed into `.safetensors` files. If a
checkpoint from an older run only contains the T3 weights, complete it in place without
retraining:

```python
from finetune import repair_checkpoint

repair_checkpoint("/output/chatterbox")   # then push_finetuned_model(...)
```

## Publishing to the Hugging Face Hub

Publishing runs automatically after training when `PUSH_TO_HUB = True`. The push:

1. validates that the checkpoint contains the fine-tuned weights and reports any missing
   frozen component,
2. filters out Trainer bookkeeping (`checkpoint-*`, `optimizer.pt`, `trainer_state.json`,
   `runs/`, caches) so only inference assets are uploaded,
3. renders a model card documenting the base model, training data, hyperparameters,
   evaluation loss, limitations and usage, and writes it as `README.md` inside the
   checkpoint directory,
4. creates the repository if needed and uploads everything in a single commit.

Authentication uses the first token found in:

1. an explicit `token=` argument,
2. the environment (`HF_TOKEN`, then `HF_WRITE_TOKEN`, then `HUGGING_FACE_HUB_TOKEN`),
3. a **Google Colab notebook secret named `HF_TOKEN`** (or `HF_WRITE_TOKEN`),
4. the same names from the **Kaggle** notebook secrets panel,
5. a token saved by `huggingface-cli login` / `notebook_login()`.

Colab secrets are not environment variables, so they are read through the userdata helper —
the same call you would write in a cell:

```python
from google.colab import userdata
userdata.get("HF_TOKEN")
```

Add `HF_TOKEN` in the notebook's **secrets** panel and enable it for the notebook, then run
the pipeline — `push_model_to_hub()` picks the token up automatically and also exports it to
`os.environ["HF_TOKEN"]` so `snapshot_download`/`from_checkpoint` are authenticated too. Use a
different secret name by setting `COLAB_SECRET_NAME` (e.g. `os.environ["COLAB_SECRET_NAME"] =
"my_hf_token"`). On Modal the token is supplied by the `ssflow` secret.

To see why a token was or was not found, run:

```python
from src.push_to_hub import describe_token_sources

describe_token_sources()   # per-source report; also included in the failure message
```

To resolve the token yourself:

```python
import os
from src.push_to_hub import resolve_hf_token

token = resolve_hf_token()   # explicit arg -> env -> Colab -> Kaggle -> hf login
if token:
    os.environ["HF_TOKEN"] = token
```

Note that a Colab secret only exists inside a Colab **notebook kernel**: code running in a
separate VM or container (for example a Modal GPU job) sees none of it and needs the
token passed in explicitly.

Push an existing checkpoint without retraining:

```python
from finetune import push_finetuned_model

push_finetuned_model("/output/chatterbox")
```

Custom run:

```python
from src.push_to_hub import HubPushConfig, push_model_to_hub

push_model_to_hub(
    "/output/chatterbox",
    HubPushConfig(
        repo_id="lyle-mlengineer/chatterbox-finetune",
        languages=("sw",),
        language_name="Swahili",
        datasets=("lyle-mlengineer/kenyan-celebs",),
        training_summary={"epochs": 1, "learning_rate": 5e-4},
        metrics={"eval_loss": 0.41},
        private=False,
        dry_run=True,          # list files and render the card without uploading
    ),
)
```

A failed upload is reported but never discards a training run that already finished.

## Inference

```python
from huggingface_hub import snapshot_download
from src.chatterbox.mtl_tts import ChatterboxMultilingualTTS

checkpoint_dir = snapshot_download(repo_id="lyle-mlengineer/chatterbox-finetune")
model = ChatterboxMultilingualTTS.from_checkpoint(checkpoint_dir + "/", "cuda")

wav = model.generate(
    "Habari yako, hii ni sauti iliyofunzwa kwa data ya Kiswahili.",
    language_id="sw",
    audio_prompt_path="prompt_wavs/kibe.wav",
)
```

`from_checkpoint` expects a directory path with a trailing separator. To serve the model
behind an HTTP endpoint, deploy the Modal app and POST to it:

```bash
modal deploy deploy.py
curl -X POST <endpoint-url> -H "Content-Type: application/json" \
  -d '{"prompt": "Habari yako, hii ni sauti iliyofunzwa kwa data ya Kiswahili."}' \
  --output output.wav
```

## Model card

Every published run ships a generated model card
(`src/model_card.py` → `README.md` in the checkpoint directory) covering model details,
intended and out-of-scope use, training data, preprocessing, hyperparameters, evaluation,
bias and risk notes, inference instructions, the file manifest, a citation block and the
license.

## Limitations

- The fine-tune is specialised for the configured target language; code-switching and other
  languages degrade.
- Speaker variety and recording conditions are bounded by the fine-tuning dataset.
- Like the base model, the checkpoint can clone a voice from a short prompt: only use
  reference audio from consenting speakers and disclose synthetic audio.
- Long utterances can drift in prosody or hallucinate words; listening tests are required
  before deployment.

## License

Apache 2.0, inherited from the base Chatterbox checkpoint. See [LICENSE](LICENSE).
