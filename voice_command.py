import speech_recognition as sr
import pyttsx3

# Initialize Speech Recognizer and Microphone
r = sr.Recognizer()
mic = sr.Microphone()

def speak(msg):
    # Re-initialize engine every time to avoid blocking issues
    engine = pyttsx3.init()
    engine.setProperty("rate", 160)
    engine.say(msg)
    engine.runAndWait()
    engine.stop()

print("System started. Say something...")

while True:
    with mic as source:
        r.adjust_for_ambient_noise(source, duration=0.5)
        print("Listening...")
        audio = r.listen(source)

    try:
        text = r.recognize_google(audio).lower()
        print("You said:", text)

        # If user says STOP, exit program
        if "stop" in text:
            speak("Stopping system")
            print("Program stopped by user")
            break

        # Otherwise repeat back the recognized text
        speak(text)

    except sr.UnknownValueError:
        print("I didn't understand that.")
    except sr.RequestError:
        print("Speech recognition failed due to network issue.")
