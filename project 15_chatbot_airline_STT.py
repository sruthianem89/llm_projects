"""
Project Summary:
This project builds an intelligent voice-enabled airline assistant chatbot for a fictional airline called FlightAI. 
It uses OpenAI's GPT-4o-mini model with function calling to dynamically respond to customer inquiries 
about flight ticket prices and handle flight bookings. Ticket prices are retrieved from one AWS DynamoDB table,
while confirmed bookings are stored in another DynamoDB table. The interface is built using Gradio, enabling 
users to speak directly using their laptop microphone.

Key Features:
1. Voice-driven chatbot interface using Gradio and `speech_recognition` for real-time audio input.
2. Integration with OpenAI GPT-4o-mini, using function calling to trigger backend logic.
3. Two AI tools supported:
   - `get_ticket_price`: Fetches ticket prices from the DynamoDB 'TicketPrices' table.
   - `book_flight`: Stores confirmed bookings into the 'FlightBookings' DynamoDB table with a generated booking ID and timestamp.
4. Text-to-speech (TTS) responses using OpenAI's speech API, played aloud with `pydub`.
5. Automatically converts live microphone input to text using the Google Web Speech API.
6. Secure credential and environment management with `python-dotenv`.

Technologies Used:
- OpenAI GPT-4o-mini (with function calling and TTS)
- Gradio (for chat UI with mic button)
- speech_recognition (for capturing and transcribing live audio)
- AWS DynamoDB (for ticket pricing and booking storage)
- boto3 (AWS SDK for Python)
- pydub (for TTS playback)
- dotenv (for secure key loading)

Example Interactions:

User clicks mic and says: "How much is a flight to Paris?"  
→ Speech is transcribed to text  
→ GPT-4o-mini recognizes pricing intent  
→ Calls `get_ticket_price(destination_city="Paris")`  
→ Fetches price from DynamoDB  
→ Responds: "The ticket price to Paris is $200." (spoken aloud)

User clicks mic and says: "Book a flight to Tokyo on August 10"  
→ Speech is transcribed to text  
→ GPT-4o-mini detects booking intent  
→ Calls `book_flight(destination_city="Tokyo", date="2025-08-10")`  
→ Stores booking in DynamoDB  
→ Responds: "Booking confirmed to Tokyo on 2025-08-10. Your booking ID is abc123-xyz456." (spoken aloud)
"""


# imports

import os
from dotenv import load_dotenv
from openai import OpenAI
import gradio as gr
import json
import boto3
import uuid
from datetime import datetime
from pydub import AudioSegment
from pydub.playback import play
import speech_recognition as sr
from io import BytesIO
import base64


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

# Access credentials (optional if boto3 is picking them up automatically)
aws_access_key = os.getenv("AWS_ACCESS_KEY_ID")
aws_secret_key = os.getenv("AWS_SECRET_ACCESS_KEY")
aws_region = os.getenv("AWS_DEFAULT_REGION")

# Create DynamoDB resource
dynamodb = boto3.resource(
    'dynamodb',
    aws_access_key_id=aws_access_key,
    aws_secret_access_key=aws_secret_key,
    region_name=aws_region
)

# Use your DynamoDB table
table = dynamodb.Table('TicketPrices')

# Reference to the bookings table
bookings_table = dynamodb.Table('FlightBookings')

def get_ticket_price(city):
    try:
        response = table.get_item(Key={'city': city.lower()})
        if 'Item' in response:
            price = response['Item']['price']
            return f"The ticket price to {city} is ${price}."
        else:
            return f"Sorry, we don't have ticket prices for {city}."
    except Exception as e:
        return f"Error fetching price: {str(e)}"
    
def book_flight(city, date):
    try:
        booking_id = str(uuid.uuid4())
        timestamp = datetime.utcnow().isoformat()

        bookings_table.put_item(
            Item={
                "booking_id": booking_id,
                "city": city.lower(),
                "travel_date": date,
                "timestamp": timestamp
            }
        )
        return f"Booking confirmed to {city} on {date}. Your booking ID is {booking_id}."
    except Exception as e:
        return f"Error booking flight: {str(e)}"

def talker(message):
    response = openai.audio.speech.create(
      model="tts-1",
      voice="onyx",    
      input=message
    )
    
    audio_stream = BytesIO(response.content)
    audio = AudioSegment.from_file(audio_stream, format="mp3")
    play(audio)
    
# Speech-to-text function
def speech_to_text():
    recognizer = sr.Recognizer()
    with sr.Microphone() as source:
        print("Listening...")
        try:
            audio = recognizer.listen(source, timeout=5)  # Listen for 5 seconds
            text = recognizer.recognize_google(audio)  # Use Google Speech Recognition
            print(f"Recognized: {text}")
            return text
        except sr.UnknownValueError:
            return "Sorry, I couldn't understand that."
        except sr.RequestError as e:
            return f"Speech recognition error: {e}"

    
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


book_flight_function = {
    "name": "book_flight",
    "description": "Book a flight to a given city on a specified date for the user.",
    "parameters": {
        "type": "object",
        "properties": {
            "destination_city": {
                "type": "string",
                "description": "The city where the user wants to fly"
            },
            "date": {
                "type": "string",
                "description": "The date of travel (e.g., 2025-08-15)"
            }
        },
        "required": ["destination_city", "date"],
        "additionalProperties": False
    }
}


# And this is included in a list of tools:

tools = [
    {"type": "function", "function": price_function},
    {"type": "function", "function": book_flight_function}
]

def chat(message, history):
    messages = [{"role": "system", "content": system_message}] + history + [{"role": "user", "content": message}]
    
    response = openai.chat.completions.create(model=MODEL, messages=messages, tools=tools)

    if response.choices[0].finish_reason=="tool_calls":
        message = response.choices[0].message
        response, city = handle_tool_call(message)
        messages.append(message)
        messages.append(response)
        response = openai.chat.completions.create(model=MODEL, messages=messages)
    
    reply = response.choices[0].message.content
    talker(reply)
    
    # Add the assistant's reply to the history
    history.append({"role": "assistant", "content": reply})

    return history,reply
    
       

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
    elif function_name == "book_flight":
        city = arguments.get('destination_city')
        date = arguments.get('date')
        confirmation = book_flight(city, date)
        response = {
            "role": "tool",
            "content": json.dumps({"confirmation": confirmation}),
            "tool_call_id": tool_call.id
        }
    return response, city
    
# Gradio interface
with gr.Blocks() as demo:
    chatbot = gr.Chatbot()
    mic_button = gr.Button("🎤 Speak")
    state = gr.State([])  # Initialize conversation history

    def respond(history):
        user_input = speech_to_text()  # Convert speech to text
        history, reply = chat(user_input, history)  # Get updated history and reply

        # Convert history to the format expected by gr.Chatbot (list of tuples)
        chatbot_history = [(entry["role"], entry["content"]) for entry in history]

        return history, chatbot_history  # Return updated history for state and chatbot

    mic_button.click(respond, inputs=[state], outputs=[state, chatbot])

demo.launch()

