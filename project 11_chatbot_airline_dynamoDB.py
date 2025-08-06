"""
Project Summary:
This project builds an intelligent airline assistant chatbot for a fictional airline called FlightAI. 
It uses OpenAI's GPT-4o-mini model with function calling to dynamically respond to customer inquiries 
about flight ticket prices and to handle flight bookings. Ticket prices are retrieved from one AWS DynamoDB table,
while confirmed bookings are stored in another DynamoDB table. The chatbot interface is built using Gradio.

Key Features:
1. Interactive chatbot interface using Gradio for real-time, user-friendly interactions.
2. Integration with OpenAI GPT-4o-mini, using function calling to dynamically invoke backend logic.
3. Supports two tools:
   - `get_ticket_price` to retrieve ticket prices from the DynamoDB 'TicketPrices' table.
   - `book_flight` to create a new booking entry in the 'FlightBookings' DynamoDB table.
4. Automatically generates a unique `booking_id`, captures the travel date, and stores a timestamp for each booking.
5. Includes text-to-speech (TTS) capability: replies from the assistant are spoken aloud using OpenAI's TTS API and `pydub`.
6. Uses secure environment variable management via `python-dotenv` to load OpenAI and AWS credentials.

Technologies Used:
- OpenAI GPT-4o-mini (with function calling and TTS)
- Gradio (for chat interface)
- AWS DynamoDB (for storing ticket prices and bookings)
- boto3 (AWS SDK for Python)
- pydub (for audio playback)
- dotenv (for secure key management)

Example Interactions:

User: "How much is a flight to Paris?"  
→ GPT-4o-mini recognizes pricing intent  
→ Calls `get_ticket_price(destination_city="Paris")`  
→ Fetches price from DynamoDB  
→ Responds: "The ticket price to Paris is $200." (spoken aloud)

User: "Book a flight to Tokyo on August 10"  
→ GPT-4o-mini recognizes booking intent  
→ Calls `book_flight(destination_city="Tokyo", date="2025-08-10")`  
→ Stores booking in DynamoDB with a generated booking ID  
→ Responds: "Booking confirmed to Tokyo on 2025-08-10. Your booking ID is 123e4567-e89b-12d3-a456-426614174000." (spoken aloud)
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
    
    return reply
    
       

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
    
gr.ChatInterface(fn=chat, type="messages").launch()