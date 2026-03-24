# record_dataset.py
import sounddevice as sd
import soundfile as sf
import numpy as np
import os
import time

SAMPLE_RATE = 16000        # ECAPA required
DURATION = 5               # seconds per sample
NUM_SAMPLES = 5            # samples per user

print("🎤 LIVE DATASET RECORDING (WAV FORMAT)")
print("--------------------------------------")

user = input("Enter user name: ").strip().lower()
user_dir = os.path.join("dataset", user)
os.makedirs(user_dir, exist_ok=True)

print(f"\nUser: {user}")
print(f"Recording {NUM_SAMPLES} samples")
print(f"Each sample: {DURATION} seconds\n")

for i in range(1, NUM_SAMPLES + 1):
    print(f"🎙 Sample {i}/{NUM_SAMPLES}")
    print("Get ready...")
    time.sleep(2)

    print("🔴 Recording...")
    audio = sd.rec(
        int(DURATION * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32"
    )
    sd.wait()

    filename = os.path.join(user_dir, f"sample_{i}.wav")
    sf.write(filename, audio, SAMPLE_RATE)

    print(f"✅ Saved: {filename}\n")
    time.sleep(1)

print("🎉 Recording completed successfully!")
