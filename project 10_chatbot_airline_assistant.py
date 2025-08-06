"""
Project Summary:
This is an AI-powered flight assistant chatbot for a fictional airline called FlightAI. 
It uses OpenAI’s GPT-4o-mini model and Gradio to provide a conversational interface 
where users can inquire about ticket prices to various cities.

Key Features:
1. Provides a user-friendly chat interface using Gradio.
2. Uses OpenAI’s function calling capabilities to extract destination city from user queries and retrieve ticket prices.
3. Calls a local function (`get_ticket_price`) to fetch prices based on a predefined dictionary of destinations.
4. Incorporates a system message to guide the assistant's tone and behavior (short, courteous, and accurate).
5. Demonstrates OpenAI’s tool-calling workflow by parsing GPT responses and handling them dynamically via Python functions.

Technologies Used:
- OpenAI GPT-4o-mini (with tool calling support)
- Gradio (for interactive chat interface)
- Python built-ins: json, os
- dotenv (for secure environment variable management)

Sample Usage:
User: "How much is a ticket to Tokyo?"
Chatbot: Calls `get_ticket_price("Tokyo")` and responds: "The ticket price to Tokyo is $300."
"""

# imports

import os
from dotenv import load_dotenv
from openai import OpenAI
import gradio as gr
import json

load_dotenv(override=True)
openai_api_key = os.getenv('OPENAI_API_KEY')

if openai_api_key:
    print(f"OpenAI API Key exists and begins {openai_api_key[:8]}")
    
# connect to open AI

openai = OpenAI()
MODEL= 'gpt-4o-mini'

# system message for the OpenAI model

system_message = "You are a helpful assistant for an Airline called FlightAI. "
system_message += "Give short, courteous answers, no more than 1 sentence. "
system_message += "Always be accurate. If you don't know the answer, say so."

ticket_prices = {"london": 100, "paris": 200, "tokyo": 300, "berlin": 400}

def get_ticket_price(city):
    return f"The ticket price to {city} is ${ticket_prices.get(city.lower(), 'unknown')}." 

# There's a particular dictionary structure that's required to describe our function:

price_function = {
    "name": "get_ticket_price",
    "description": "Get the price of a return ticket to the destination city. Call this whenever you need to know the ticket price, for example when a customer asks 'How much is a ticket to this city'",
    "parameters": {
        "type": "object",
        "properties": {
            "destination_city": {
                "type": "string",
                "description": "The city that the customer wants to travel to",
            },
        },
        "required": ["destination_city"],
        "additionalProperties": False
    }
}

# And this is included in a list of tools:

tools = [{"type": "function", "function": price_function}]

def chat(message, history):
    messages = [{"role": "system", "content": system_message}] + history + [{"role": "user", "content": message}]
    
    response = openai.chat.completions.create(model=MODEL, messages=messages, tools=tools)

    if response.choices[0].finish_reason=="tool_calls":
        message = response.choices[0].message
        response, city = handle_tool_call(message)
        messages.append(message)
        messages.append(response)
        response = openai.chat.completions.create(model=MODEL, messages=messages)
    
    return response.choices[0].message.content

    """
    sample GPT-4o-mini response:
        {
        "tool_calls": [
            {
            "id": "call_abc123",
            "function": {
                "name": "get_ticket_price",
                "arguments": "{\"destination_city\": \"Tokyo\"}"
            }
            }
        ]
        }
    """

def handle_tool_call(message):
    tool_call = message.tool_calls[0]
    function_name = tool_call.function.name 
    arguments = json.loads(tool_call.function.arguments)
    city = arguments.get('destination_city')
    if function_name == "get_ticket_price":
        price = get_ticket_price(city)
        response = {
            "role": "tool",
            "content": json.dumps({"destination_city": city,"price": price}),
            "tool_call_id": tool_call.id
        }
    return response, city
    
gr.ChatInterface(fn=chat, type="messages").launch()

