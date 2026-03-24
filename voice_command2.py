from vosk import Model, KaldiRecognizer
import sounddevice as sd
import pyttsx3
import json
import time

model = Model("vosk-model-small-en-us-0.15")   # or multilingual model
rec = KaldiRecognizer(model, 16000)
rec.SetWords(True)

def speak(text):
    engine = pyttsx3.init()
    engine.setProperty('rate', 150)
    engine.say(text)
    engine.runAndWait()
    engine.stop()

# Keyword map
keyword_map = {
    "left": ["left", "lift", "lept"],
    "right": ["right", "write", "rite"],
    "up": ["up"],
    "down": ["down"],
    "hi": ["hi", "hai"],
    "hello": ["hello", "hallo"],
    "stop": ["stop", "top"]
}

last_command = None
last_time = time.time()

print("Calibrating microphone...")
sd.sleep(1000)
print("Calibration complete. Say a command:")

with sd.RawInputStream(samplerate=16000, blocksize=8000, dtype='int16', channels=1) as stream:
    while True:
        data, _ = stream.read(4000)

        if rec.AcceptWaveform(bytes(data)):
            result = json.loads(rec.Result())
            text = result.get("text", "").strip()

            if text:
                print("RAW:", text)

                detected = None
                # Match by exact word, not substring
                words = text.split()

                for cmd, variants in keyword_map.items():
                    for v in variants:
                        if v in words:
                            detected = cmd
                            break
                    if detected:
                        break

                now = time.time()

                if detected:
                    # Debounce: ignore same command within 1 second
                    if detected != last_command or (now - last_time) > 1.0:
                        print("COMMAND:", detected)
                        speak(detected)
                        last_command = detected
                        last_time = now

                        if detected == "stop":
                            speak("Stopping program")
                            break

                # Reset recognizer fully
                rec = KaldiRecognizer(model, 16000)
                rec.SetWords(True)
