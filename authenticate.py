# authenticate.py
import sounddevice as sd
import numpy as np
from scipy.io.wavfile import write
import torch
import os
import torchaudio
import soundfile as sf
from speechbrain.inference import EncoderClassifier

THRESHOLD = 0.50

classifier = EncoderClassifier.from_hparams(
    source="speechbrain/spkrec-ecapa-voxceleb",
    run_opts={"device": "cpu"}
)

print("🎙 Speak for authentication (5 seconds)...")
fs = 16000
audio = sd.rec(int(5 * fs), samplerate=fs, channels=1)
sd.wait()
write("test.wav", fs, audio)

try:
    signal, _ = torchaudio.load("test.wav")
except Exception:
    data, _ = sf.read("test.wav", always_2d=True, dtype="float32")
    signal = torch.from_numpy(data[:, 0]).unsqueeze(0)

with torch.no_grad():
    test_embedding = classifier.encode_batch(signal)
    test_embedding = test_embedding.squeeze().cpu().numpy().flatten()
    test_embedding = test_embedding / np.linalg.norm(test_embedding)


best_user = None
best_score = -1

for file in os.listdir("embeddings"):
    user = file.replace(".npy", "")
    enrolled = np.load(f"embeddings/{file}").flatten()

    if enrolled.shape[0] != test_embedding.shape[0]:
        continue

    score = np.dot(test_embedding, enrolled) / (
        np.linalg.norm(test_embedding) * np.linalg.norm(enrolled)
    )

    if score > best_score:
        best_score = score
        best_user = user

os.remove("test.wav")

print(f"\n🔍 Predicted Speaker: {best_user}")
print(f"📊 Similarity Score: {best_score:.2f}")

if best_score >= THRESHOLD:
    print(f"🟢 ACCESS GRANTED — Welcome {best_user}")
elif best_score >= 0.30:
    print("🟡 VOICE UNCERTAIN — Please try again")
else:
    print("🔴 ACCESS DENIED — Unknown speaker")
