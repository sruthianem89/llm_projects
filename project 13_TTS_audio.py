"""
Project Summary:
This script converts text input into speech audio using OpenAI's Text-to-Speech (TTS) API and plays the resulting audio.
It leverages the 'pydub' library to process and play audio streams directly in Python.

Key Features:
1. Uses OpenAI's TTS API (model 'tts-1') with the 'onyx' voice to generate speech from text.
2. Converts the raw audio bytes returned by the API into an audio segment using pydub.
3. Plays the generated audio in real-time.
4. Loads API keys securely from environment variables using python-dotenv.

Technologies Used:
- OpenAI API (Text-to-Speech)
- pydub (for audio processing and playback)
- io.BytesIO (to handle in-memory audio data)
- dotenv for environment variable management

Example Usage:
Calling `talker("Hello, how can I help you today?")` generates speech audio saying the given text and plays it.
"""

from pydub import AudioSegment
from pydub.playback import play
from openai import OpenAI
from io import BytesIO
import base64
from PIL import Image
import os
from dotenv import load_dotenv

load_dotenv(override=True)
openai_api_key = os.getenv('OPENAI_API_KEY')

if openai_api_key:
    print(f"OpenAI API Key exists and begins {openai_api_key[:8]}")

openai = OpenAI()

def talker(message):
    response = openai.audio.speech.create(
      model="tts-1",
      voice="onyx",    
      input=message
    )
    
    audio_stream = BytesIO(response.content)
    audio = AudioSegment.from_file(audio_stream, format="mp3")
    play(audio)

talker("Hello, how can I help you today?")
    
