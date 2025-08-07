"""
Project Summary:
Built a Python-to-C++ code optimization tool that leverages OpenAI’s GPT-4o-mini model to convert Python scripts into high-performance C++ code optimized for execution on Apple M1 Macs. The tool streams generated C++ code in real-time and writes it to an optimized.cpp file. Designed for minimal cost and maximum performance.

Key Features:
1. Converts Python code into optimized C++ using GPT-4o-mini.
2. Ensures output matches original Python behavior with emphasis on speed and numeric accuracy.
3. Uses environment variables securely with support for .env API key loading.
4. Outputs generated C++ code to a file for easy compilation and testing.
5. Supports real-time streaming of model output in the terminal.

Technologies Used:
- OpenAI GPT-4o-mini via OpenAI Python SDK
- Python libraries: dotenv, os, io, subprocess, gradio, IPython.display
- .env for managing sensitive API keys securely

"""

import os
import io
import sys
from dotenv import load_dotenv
from openai import OpenAI
import google.generativeai
import anthropic
from IPython.display import Markdown, display, update_display
import gradio as gr
import subprocess


# environment

load_dotenv(override=True)
os.environ['OPENAI_API_KEY'] = os.getenv('OPENAI_API_KEY', 'your-key-if-not-using-env')


# initialize
# NOTE - option to use ultra-low cost models by uncommenting last 2 lines

openai = OpenAI()

# Want to keep costs ultra-low? Uncomment these lines:
OPENAI_MODEL = "gpt-4o-mini"

system_message = "You are an assistant that reimplements Python code in high performance C++ for an M1 Mac. "
system_message += "Respond only with C++ code; use comments sparingly and do not provide any explanation other than occasional comments. "
system_message += "The C++ response needs to produce an identical output in the fastest possible time."

def user_prompt_for(python):
    user_prompt = "Rewrite this Python code in C++ with the fastest possible implementation that produces identical output in the least time. "
    user_prompt += "Respond only with C++ code; do not explain your work other than a few comments. "
    user_prompt += "Pay attention to number types to ensure no int overflows. Remember to #include all necessary C++ packages such as iomanip.\n\n"
    user_prompt += python
    return user_prompt

def messages_for(python):
    return [
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_prompt_for(python)}
    ]        

def stream_gpt(python):    
    stream = openai.chat.completions.create(model=OPENAI_MODEL, messages=messages_for(python), stream=True)
    reply = ""
    for chunk in stream:
        fragment = chunk.choices[0].delta.content or ""
        reply += fragment
        yield reply.replace('```cpp\n','').replace('```','')
    
with gr.Blocks() as ui:
    with gr.Row():
        python = gr.Textbox(label="Python code:", lines=10, value=python_hard)
        cpp = gr.Textbox(label="C++ code:", lines=10)
        convert = gr.Button("Convert code")

    convert.click(optimize, inputs=[python], outputs=[cpp])

ui.launch(inbrowser=True)
