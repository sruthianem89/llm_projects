"""
Project Summary:
Developed an interactive multi-model chatbot using Gradio that streams real-time responses from both OpenAI GPT-4o-mini and Ollama's LLaMA 3.2. The interface allows users to select the model and receive markdown-formatted responses in a clean, user-friendly UI.

Key Features:
1. Clean and responsive UI built using Gradio.
2. Supports two LLMs: OpenAI GPT-4o-mini (cloud) and LLaMA 3.2 via Ollama (local).
3. Real-time streaming of model responses to improve user experience.
4. Uses environment variables securely via `.env` file for managing API keys.
5. Includes proper error handling and modular code structure for extensibility.

Technologies Used:
- OpenAI GPT-4o-mini via OpenAI API
- LLaMA 3.2 via Ollama (local inference)
- Gradio (for user interface)
- Python libraries: dotenv, requests, BeautifulSoup

"""
# imports

import os
import requests
from bs4 import BeautifulSoup
from typing import List
from dotenv import load_dotenv
from openai import OpenAI
import google.generativeai
import anthropic
import ollama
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

# A generic system message - no more snarky adversarial AIs!

system_message = "You are a helpful assistant that responds in markdown"

# call to GPT-4o-mini 

def message_gpt(prompt):
    messages = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": prompt}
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


def message_llama(prompt):
    """
    Streams the response from the Llama model and yields the result incrementally.
    """
    llama_stream = ollama.chat(
        model='llama3.2',
        messages=[
            {"role": "system", "content": system_message},
            {"role": "user", "content": prompt}
        ],
        stream=True
    )

    # Stream and yield the response incrementally
    response = ""
    for chunk in llama_stream:
        content_piece = chunk.get("message", {}).get("content", "")
        response += content_piece
        cleaned_response = response.replace("```", "").replace("markdown", "")
        yield cleaned_response  
        
def stream_model(prompt, model):
    if model=="GPT":
        result = message_gpt(prompt)
    elif model=="LLAMA":
        result = message_llama(prompt)
    else:
        raise ValueError("Unknown model")
    yield from result

# Inputs and Outputs

view = gr.Interface(
    fn=stream_model,
    inputs=[gr.Textbox(label="Your message:"), gr.Dropdown(["GPT", "LLAMA"], label="Select model", value="GPT")],
    outputs=[gr.Markdown(label="Response:")],
    flagging_mode="never"
)
view.launch()