"""
Project Summary:
Developed an interactive real-time translation assistant using Gradio that streams responses from OpenAI's GPT-4o model. Users can select a target language (e.g., French or Spanish), and the assistant generates translated responses in markdown format within a clean, user-friendly UI.

Key Features:
1. Clean and responsive UI built using Gradio.
2. Streams real-time translations from OpenAI GPT-4o.
3. Supports language selection by the user.
4. Uses environment variables securely via `.env` file for API key management.
5. Modular structure allows easy extension to additional models or features.

Technologies Used:
- OpenAI GPT-4o via OpenAI API
- Gradio (for user interface)
- Python libraries: dotenv

"""
# imports

import os
import requests
from typing import List
from dotenv import load_dotenv
from openai import OpenAI
from IPython.display import Markdown, display, update_display


import gradio as gr # gradio for UI

# Load environment variables in a file called .env

load_dotenv(override=True)
openai_api_key = os.getenv('OPENAI_API_KEY')

if openai_api_key:
    print(f"OpenAI API Key exists and begins {openai_api_key[:8]}")
    
# connect to open AI

openai = OpenAI()

# system message for the OpenAI model

system_message = "You are a helpful assistant that converts the user prompt to a language of their choice."

# call to GPT-4o-mini 

def language_model(prompt, language):
    messages = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": f"{prompt} in {language}"}
      ]
    stream = openai.chat.completions.create(
        model='gpt-4o-mini',
        messages=messages,
        stream=True
    )
    result = ""
    for chunk in stream:
        result += chunk.choices[0].delta.content or ""
        yield result
        

# Inputs and Outputs

view = gr.Interface(
    fn=language_model,
    inputs=[gr.Textbox(label="Your message:"), gr.Dropdown(["French", "Spanish"], label="Select language", value="French")],
    outputs=[gr.Markdown(label="Response:")],
    flagging_mode="never"
)
view.launch()