"""
Project Summary:
This is a Python-based interactive chatbot application built using Gradio and OpenAI’s GPT-4o-mini model. 
The chatbot accepts user messages and streams back assistant responses in real time, maintaining conversational context.

Key Features:
1. Loads API keys securely from a `.env` file using `python-dotenv`.
2. Uses OpenAI’s GPT-4o-mini model for generating responses via the Python SDK.
3. Maintains full message history between user and assistant using Gradio's chat interface.
4. Supports streaming responses to provide smoother, real-time user experience.

Technologies Used:
- OpenAI GPT-4o-mini (via OpenAI Python SDK)
- Gradio for chat UI
- dotenv for environment variable management

"""

# imports

import os
from dotenv import load_dotenv
from openai import OpenAI
import gradio as gr

load_dotenv(override=True)
openai_api_key = os.getenv('OPENAI_API_KEY')

if openai_api_key:
    print(f"OpenAI API Key exists and begins {openai_api_key[:8]}")
    
# connect to open AI

openai = OpenAI()
MODEL= 'gpt-4o-mini'

# system message for the OpenAI model

system_message = "You are a helpful assistant"

def chat(message, history):
    messages = [{"role": "system", "content": system_message}] + history + [{"role": "user", "content": message}]

    stream = openai.chat.completions.create(model=MODEL, messages=messages, stream=True)

    response = ""
    for chunk in stream:
        response += chunk.choices[0].delta.content or ''
        yield response


gr.ChatInterface(fn=chat, type="messages").launch()

