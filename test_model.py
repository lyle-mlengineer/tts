from huggingface_hub import snapshot_download
from src.chatterbox.mtl_tts import ChatterboxMultilingualTTS

checkpoint_dir = snapshot_download(repo_id="lyle-mlengineer/chatterbox-finetune")
model = ChatterboxMultilingualTTS.from_checkpoint(checkpoint_dir + "/", "cuda")

wav = model.generate(
    "Habari yako, hii ni sauti iliyofunzwa kwa data ya Kiswahili.",
    language_id="sw",
    audio_prompt_path="prompt_wavs/kibe.wav",
)