# enroll_dataset.py
import os
import numpy as np
import torch
import torchaudio
import soundfile as sf
from speechbrain.inference import EncoderClassifier

# Avoid symlink creation on Windows when downloading models from Hugging Face
os.environ["HF_HUB_DISABLE_SYMLINKS"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

DATASET_DIR = "dataset"
EMB_DIR = "embeddings"
os.makedirs(EMB_DIR, exist_ok=True)

classifier = EncoderClassifier.from_hparams(
    source="speechbrain/spkrec-ecapa-voxceleb",
    run_opts={"device": "cpu"},
    savedir="pretrained_models"
)

print("📦 Enrolling users from dataset...\n")

for user in os.listdir(DATASET_DIR):
    user_path = os.path.join(DATASET_DIR, user)
    if not os.path.isdir(user_path):
        continue

    embeddings = []

    for file in os.listdir(user_path):
        if not file.lower().endswith(".wav"):
            continue

        wav_path = os.path.join(user_path, file)

        try:
            signal, sr = torchaudio.load(wav_path)
        except Exception:
            data, sr = sf.read(wav_path, always_2d=True, dtype="float32")
            signal = torch.from_numpy(data[:, 0]).unsqueeze(0)

        if sr != 16000:
            signal = torchaudio.functional.resample(signal, sr, 16000)

        with torch.no_grad():
            emb = classifier.encode_batch(signal)
            emb = emb.squeeze().cpu().numpy().flatten()

        if emb.ndim == 1 and emb.shape[0] == 192:
            embeddings.append(emb)
        else:
            print(f"⚠️ Skipped invalid embedding: {wav_path}")

    if embeddings:
        avg_embedding = np.mean(np.stack(embeddings), axis=0)
        np.save(f"{EMB_DIR}/{user}.npy", avg_embedding)
        print(f"✅ Enrolled: {user}")

print("\n🎉 All users enrolled successfully!")
