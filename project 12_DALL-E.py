"""
Project Summary:
This script generates a vibrant pop-art style vacation image for a given city using OpenAI's DALL·E 3 image generation model.
It decodes the base64-encoded image data returned from the API and displays the image using the Python Imaging Library (PIL).

Key Features:
1. Uses OpenAI's DALL·E 3 model to generate images from textual prompts.
2. Converts base64-encoded image data from the API response into an image.
3. Displays the generated image using PIL's image viewer.
4. Loads API keys securely from environment variables using python-dotenv.

Technologies Used:
- OpenAI API (DALL·E 3 image generation)
- Python Imaging Library (PIL) for image display
- base64 and io modules for decoding and handling image data
- dotenv for environment variable management

Example Usage:
Calling `artist("Paris")` returns a generated image representing a vacation in Paris.
The script then displays this image.
"""
# Some imports for handling images

import base64
from io import BytesIO
from PIL import Image
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(override=True)
openai_api_key = os.getenv('OPENAI_API_KEY')

if openai_api_key:
    print(f"OpenAI API Key exists and begins {openai_api_key[:8]}")

openai = OpenAI()

def artist(city):
    image_response = openai.images.generate(
            model="dall-e-3",
            prompt=f"An image representing a vacation in {city}, showing tourist spots and everything unique about {city}, in a vibrant pop-art style",
            size="1024x1024",
            n=1,
            response_format="b64_json",
        )
    image_base64 = image_response.data[0].b64_json
    image_data = base64.b64decode(image_base64)
    return Image.open(BytesIO(image_data))
    
    
image= artist("Paris")
image.show()
