"""
Project Summary:
This project builds an intelligent airline assistant chatbot for a fictional airline called FlightAI.
It uses OpenAI's GPT-4o-mini model with function calling capabilities to dynamically respond to customer inquiries
about flight ticket prices, which are stored in an AWS DynamoDB table. The chat interface is built using Gradio.

Key Features:
1. Interactive chat interface built using Gradio to simulate a real-time conversational experience.
2. Integration with OpenAI GPT-4o-mini, leveraging function calling to handle specific queries such as ticket pricing.
3. A tool schema defined to instruct GPT when and how to call the `get_ticket_price` function with relevant parameters.
4. Live retrieval of flight ticket prices from a DynamoDB table based on the user's requested destination city.
5. Text-to-speech conversion of the chatbot's replies for an enhanced multimodal user experience.
6. Dynamic generation of themed images related to the travel destination using OpenAI's DALL·E image generation API.
7. Secure management of API keys and AWS credentials through environment variables loaded via python-dotenv.

Technologies Used:
- OpenAI GPT-4o-mini (with function calling)
- Gradio (for interactive chat UI)
- AWS DynamoDB (for ticket price storage and retrieval)
- boto3 (AWS SDK for Python)
- pydub (for audio playback of text-to-speech)
- PIL (Python Imaging Library) for handling generated images
- dotenv (for secure environment variable management)

Example Interaction:
User: "How much is a flight to Paris?"
GPT-4o-mini determines a function call is needed → calls `get_ticket_price(destination_city="Paris")` →
The price is fetched from DynamoDB → Chatbot responds with "The ticket price to Paris is $200."
Simultaneously, the chatbot generates a vibrant image of Paris and plays a spoken version of the reply.

"""

# imports

import os
from dotenv import load_dotenv
from openai import OpenAI
import gradio as gr
import json
import boto3
from pydub import AudioSegment
from pydub.playback import play
from openai import OpenAI
from io import BytesIO
import base64
from PIL import Image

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

def talker(message):
    response = openai.audio.speech.create(
      model="tts-1",
      voice="onyx",    
      input=message
    )
    
    audio_stream = BytesIO(response.content)
    audio = AudioSegment.from_file(audio_stream, format="mp3")
    play(audio)

def artist(city):
    image_response = openai.images.generate(
            model="dall-e-3",
            prompt=f"An image representing a vacation in {city}, showing tourist spots and everything unique about {city}, in a vibrant pop-art style",
            size="1024x1024",
            n=1,
            response_format="b64_json",
        )
    image_base64 = image_response.data[0].b64_json
    image_data = base64.b64decode(image_base64)
    return Image.open(BytesIO(image_data))



def chat(history):
    messages = [{"role": "system", "content": system_message}] + history
    response = openai.chat.completions.create(model=MODEL, messages=messages, tools=tools)
    image = None
    
    if response.choices[0].finish_reason=="tool_calls":
        message = response.choices[0].message
        response, city = handle_tool_call(message)
        messages.append(message)
        messages.append(response)
        image = artist(city)
        response = openai.chat.completions.create(model=MODEL, messages=messages)
        
    reply = response.choices[0].message.content
    history += [{"role":"assistant", "content":reply}]

    talker(reply)
    
    return history, image
    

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
    
with gr.Blocks() as ui:
    with gr.Row():
        chatbot = gr.Chatbot(height=500, type="messages")
        image_output = gr.Image(height=500)
    with gr.Row():
        entry = gr.Textbox(label="Chat with our AI Assistant:")
    with gr.Row():
        clear = gr.Button("Clear")

    def do_entry(message, history):
        history += [{"role":"user", "content":message}]
        return "", history

    entry.submit(do_entry, inputs=[entry, chatbot], outputs=[entry, chatbot]).then(
        chat, inputs=chatbot, outputs=[chatbot, image_output]
    )
    clear.click(lambda: None, inputs=None, outputs=chatbot, queue=False)

ui.launch(inbrowser=True)