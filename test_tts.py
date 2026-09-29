import sys
import os

# Add src to pythonpath so it can find newgen
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import logging
import asyncio

logging.basicConfig(level=logging.INFO)

def test_tts():
    try:
        from newgen.experience.audio_manager import AudioManager
        audio = AudioManager()
        print("Testing TTS engine...")
        audio.speak("Hello, this is a test of the text to speech engine.")
        print("Test completed.")
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"Error during TTS test: {e}")

if __name__ == "__main__":
    test_tts()
