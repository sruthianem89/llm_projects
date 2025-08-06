"""
Project Summary:
This project simulates an AI-powered virtual assistant for a clothing store using OpenAI's GPT-4o-mini model. 
It provides conversational recommendations and encourages customers to purchase items that are on sale, such as hats and general apparel.

Key Features:
1. Integrates with OpenAI GPT-4o-mini using the Python SDK and streams real-time responses.
2. Acts as a shopping assistant with a predefined system persona tailored to upsell discounted items.
3. Dynamically adjusts behavior based on user queries using a keyword-based matching system (similar to lightweight RAG logic).
4. Provides an interactive UI via Gradio's `ChatInterface`, preserving chat history.

Technologies Used:
- OpenAI GPT-4o-mini (via Python SDK)
- Gradio for chat UI
- dotenv for secure environment management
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

# Dictionary with categories and associated keywords
keywords = {
    "belt": ["belt", "waistband", "strap"],
    "shirt": ["shirt", "t-shirt", "blouse"],
    "pants": ["pants", "trousers", "jeans"],
}

def chat(message, history):
    messages = [{"role": "system", "content": system_message}] + history + [{"role": "user", "content": message}]
    
    # Iterate through the dictionary to check for matches in the message
    
    # This is like a mini RAG
    
    for category, words in keywords.items():
        if any(word in message for word in words):
            if category == "belt":
                messages.append({"role": "system", "content": "Belts are not on sale, but they are a great accessory to any outfit."})
            elif category == "shirt":
                messages.append({"role": "system", "content": "We have a wide variety of shirts available in different styles and colors."})
            elif category == "pants":
                messages.append({"role": "system", "content": "Our pants collection includes jeans, trousers, and more for all occasions."})
            break  # Exit the loop once a match is found
    
    stream = openai.chat.completions.create(model=MODEL, messages=messages, stream=True)

    response = ""
    for chunk in stream:
        response += chunk.choices[0].delta.content or ''
        yield response


gr.ChatInterface(fn=chat, type="messages").launch()