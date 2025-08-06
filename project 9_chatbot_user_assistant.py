"""
Project Summary:
This project is a conversational AI assistant for a fictional clothing store, built using OpenAI's GPT-4o-mini model and Gradio's chat UI. 
It includes both a system persona and a pre-defined context history to make the assistant feel more intelligent and context-aware.

Key Features:
1. Uses OpenAI GPT-4o-mini via Python SDK to generate conversational responses.
2. Pre-loads relevant context examples (e.g., prior Q&A) to improve response accuracy for similar queries.
3. Encourages users to purchase discounted items like hats and general clothing.
4. Implements a real-time chat interface using Gradio's `ChatInterface`.

Technologies Used:
- OpenAI GPT-4o-mini (streaming via Python SDK)
- Gradio for chat UI
- dotenv for secure API key management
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

system_message = "You are a helpful assistant in a clothes store. You should try to gently encourage \
the customer to try items that are on sale. Hats are 60% off, and most other items are 50% off. \
For example, if the customer says 'I'm looking to buy a hat', \
you could reply something like, 'Wonderful - we have lots of hats - including several that are part of our sales event.'\
Encourage the customer to buy hats if they are unsure what to get."

context_conversation = [    
        {"role": "user", "content": "Do you have belts?"},
        {"role": "assistant", "content": "We don't sell belts. This is a clothes store."},
        {"role": "user", "content": "Do you have shirts?"},
        {"role": "assistant", "content": "We have a wide variety of shirts available in different styles and colors."},
        {"role": "user", "content": "Do you have chocolates?"},
        {"role": "assistant", "content": "Sorry, we are not a chocolate store."},
    ]


def chat(message, history):
    messages = [{"role": "system", "content": system_message}] + context_conversation + history + [{"role": "user", "content": message}]
    
    stream = openai.chat.completions.create(model=MODEL, messages=messages, stream=True)

    response = ""
    for chunk in stream:
        response += chunk.choices[0].delta.content or ''
        yield response
    
gr.ChatInterface(fn=chat, type="messages").launch()