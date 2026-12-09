import modal
from dataclasses import dataclass
import logging
from pathlib import Path
import os
from huggingface_hub import create_repo, upload_folder
from fastapi.responses import StreamingResponse

logging.basicConfig(level=logging.INFO)

APP_NAME: str = "chatterbox-finetune"

CACHE_VOLUME_NAME = "hf-cache"
OUTPUT_VOLUME_NAME = "outputs"
AUDIO_VOLUME_NAME = "audio"
CACHE_DIR = "/cache"
OUTPUT_DIR = "/output"
AUDIO_DIR = "/audio"
MODEL_DIR: str = "chatterbox"
PRE_TRAINED_MODEL_DOWNLOAD_DIR: str = "pretrained"
VOICE_PROMPTS_DIR: str = "prompt_wavs"

GPU = "T4"
SECRET_NAME = "ssflow"
DEVICE: str = "cuda"

DATASET_NAME: str = "lyle-mlengineer/kenyan-celebs"
MODEL_NAME: str = "ResembleAI/chatterbox" 
MODEL_OUTPUT_NAME: str = "chatterbox-finetune"

LANGUAGE_CODE: str = "sw"
MAX_TEXT_LEN: int = 256
MAX_SPEECH_LEN: int = 800
AUDIO_PROMPT_DURATION: float = 5.0

MINUTES = 60
HOURS = 60 * MINUTES


cache_volume = modal.Volume.from_name(CACHE_VOLUME_NAME, create_if_missing=True)
output_volume = modal.Volume.from_name(OUTPUT_VOLUME_NAME, create_if_missing=True)
audio_volume = modal.Volume.from_name(AUDIO_VOLUME_NAME, create_if_missing=True)

# 1. Configure the remote container image
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install_from_requirements("requirements.txt")
    .add_local_python_source("src", copy=True)
    .add_local_dir("prompt_wavs/", "/root/prompt_wavs", copy=True)
    .env({
        "HF_XET_HIGH_PERFORMANCE": "1",  # Faster downloads from Hugging Face
        "HF_HOME": CACHE_DIR,  # Cache directory for Hugging Face
    })
)

app = modal.App(
    APP_NAME, 
    image=image,
)

@app.cls(
    image=image,
    gpu=GPU,
    timeout=10 * MINUTES,
    scaledown_window=10 * MINUTES,
    volumes={CACHE_DIR: cache_volume, OUTPUT_DIR: output_volume, AUDIO_DIR: audio_volume},
    secrets=[modal.Secret.from_name(SECRET_NAME)],
)
class Chatterbox:
    model_name: str = modal.parameter(default=MODEL_OUTPUT_NAME)

    @modal.enter()
    def load_model(self):
        """Load the model and processor on container startup."""
        from src.chatterbox.mtl_tts import ChatterboxMultilingualTTS

        model_path = f"{OUTPUT_DIR}/{MODEL_DIR}/"
        print(f"Loading model from {model_path}")
        self.model = ChatterboxMultilingualTTS.from_checkpoint(model_path, DEVICE)
        # os.environ["HF_TOKEN"] = os.environ["HF_READ_TOKEN"]
        # self.model = ChatterboxMultilingualTTS.from_pretrained(device=DEVICE)
        print("Model loaded successfully.")

    @modal.method()
    def generate(self, prompt: str, speaker: str = "Abel") -> bytes:
        # Generate audio waveform from the input text
        import io
        import torchaudio as ta

        wav = self.model.generate(
            prompt,
            audio_prompt_path=f"/root/prompt_wavs/{speaker.lower()}.wav",
            language_id=LANGUAGE_CODE,
        )

        # MODEL_REPO = "lyle-mlengineer/chatterbox-finetune"
        # LOCAL_CHECKPOINT_DIR = f"{OUTPUT_DIR}/{MODEL_DIR}/"
        # HF_TOKEN: str = os.environ["HF_WRITE_TOKEN"]
        # print(f"Creating repo {MODEL_REPO}")
        # create_repo(
        #     repo_id=MODEL_REPO,
        #     repo_type="model",
        #     exist_ok=True,
        #     token=HF_TOKEN,
        # )
        # print(f"Created repo {MODEL_REPO}")
        # print(f"Uploading fine-tuned Chatterbox TTS checkpoints to {MODEL_REPO}")
        # upload_folder(
        #     repo_id=MODEL_REPO,
        #     folder_path=LOCAL_CHECKPOINT_DIR,
        #     path_in_repo=".",
        #     commit_message="Upload fine-tuned Chatterbox TTS checkpoints",
        #     token=HF_TOKEN,
        # )
        # print(f"Uploaded fine-tuned Chatterbox TTS checkpoints to {MODEL_REPO}")

        # wav = self.model.generate(prompt, language_id = "sw")

        # Convert the waveform to bytes
        buffer = io.BytesIO()
        ta.save(buffer, wav, self.model.sr, format="wav")
        buffer.seek(0)
        return buffer.read()

    @modal.fastapi_endpoint(docs=True, method="POST")
    def api_endpoint(self, prompt: str):
        import io
        # Get the audio bytes from the generate method
        audio_bytes = self.generate.local(prompt)

        # MODEL_REPO = "chatterbox-finetune"
        # LOCAL_CHECKPOINT_DIR = f"{OUTPUT_DIR}/{MODEL_DIR}/"
        # HF_TOKEN: str = os.getenv("HF_WRITE_TOKEN")
        # print(f"Creating repo {MODEL_REPO}")
        # create_repo(
        #     repo_id=MODEL_REPO,
        #     repo_type="model",
        #     exist_ok=True,
        #     token=HF_TOKEN,
        # )
        # print(f"Created repo {MODEL_REPO}")
        # print(f"Uploading fine-tuned Chatterbox TTS checkpoints to {MODEL_REPO}")
        # upload_folder(
        #     repo_id=MODEL_REPO,
        #     folder_path=LOCAL_CHECKPOINT_DIR,
        #     path_in_repo=".",
        #     commit_message="Upload fine-tuned Chatterbox TTS checkpoints",
        # )
        # print(f"Uploaded fine-tuned Chatterbox TTS checkpoints to {MODEL_REPO}")

        # Return the audio as a streaming response with appropriate MIME type.
        # This allows for browsers to playback audio directly.
        return StreamingResponse(
            io.BytesIO(audio_bytes),
            media_type="audio/wav",
        )
    
@app.local_entrypoint()
def test(
    prompt: str = "But najua akili yenu imeenda huko kwingine. Huko kwingine pia it is better to ask for forgiveness. It is easier because tuseme wacha nikuambie example. Kuna mahali nilikua nafanya event Kisumu. Lori yenye ilikuja ikashindwa kufanya U-turn. So nikaanza kuambiwa, si uulize mwenye hii boma ka tunaweza bomoa fence yake alafu tumtengenezee. Sasa huyu mtu aliuliza before nifike hapo akakataa muone venye hiyo gari yenu itapita hapo na hakuna venye inaweza piga U-turn, barabara ni ndogo.",
    output_path: str = "tmp/chatterbox-tts/output.wav",
):
    chatterbox = Chatterbox()
    audio_bytes = chatterbox.generate.remote(prompt=prompt, speaker="Kibe")

    # Save the audio bytes to a file
    import pathlib

    output_path = pathlib.Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(audio_bytes)
    print(f"Audio saved to {output_path}")