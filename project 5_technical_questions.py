"""
Project Summary:
This project is a Python-based tool that leverages OpenAI API and Ollama to answer technical questions with detailed explanations. 

Key Features:
1. Accepts a technical question as input.
2. Uses OpenAI's GPT-4o-mini model to provide a streaming response with an explanation.
3. Uses Ollama's Llama 3.2 model to provide an alternative explanation.
4. Displays responses in real-time using Markdown streaming.

Technologies Used:
- OpenAI API (GPT-4o-mini)
- Ollama API (Llama 3.2)
- Environment management: dotenv
- Real-time Markdown rendering: IPython.display
"""

# imports
import os
import requests
import json
from typing import List
from dotenv import load_dotenv
from bs4 import BeautifulSoup
from IPython.display import Markdown, display, update_display
from openai import OpenAI
import ollama

# constants

MODEL_GPT = 'gpt-4o-mini'
MODEL_LLAMA = 'llama3.2'

# set up environment

load_dotenv(override=True)
api_key = os.getenv('OPENAI_API_KEY')

if api_key and api_key.startswith('sk-proj-') and len(api_key)>10:
    print("API key looks good so far")
else:
    print("There might be a problem with your API key? Please visit the troubleshooting notebook!")
    
openai = OpenAI()

# here is the question; type over this to ask something new

question = """
Please explain what this code does and why:
yield from {book.get("author") for book in books if book.get("author")}
"""

# Get gpt-4o-mini to answer, with streaming
stream = openai.chat.completions.create(
    model = MODEL_GPT,
    messages = [
        {"role": "system", "content": "You are a tool that will take a question and respond with an explanation"},
        {"role": "user", "content": question}
    ],
    stream = True
)

# Markdown & Streaming

response = ""
display_handle = display(Markdown(""), display_id=True)
for chunk in stream:
    response += chunk.choices[0].delta.content or ''
    response = response.replace("```","").replace("markdown", "")
    update_display(Markdown(response), display_id=display_handle.display_id)
    
    
# Get Llama 3.2 to answer
llama_stream = ollama.chat(
    model = MODEL_LLAMA,
    messages = [
        {"role": "system", "content": "You are a tool that will take a question and respond with an explanation"},
        {"role": "user", "content": question}
    ],
    stream = True
)

# Display output as it streams
response = ""
display_handle = display(Markdown(""), display_id=True)

for chunk in llama_stream:
    content_piece = chunk.get("message", {}).get("content", "")
    response += content_piece
    cleaned_response = response.replace("```", "").replace("markdown", "")
    update_display(Markdown(cleaned_response), display_id=display_handle.display_id)
    
