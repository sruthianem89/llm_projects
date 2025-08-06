"""
LLM API Integration using OpenAI GPT-4o | Python, OpenAI API
Built a Python-based workflow leveraging OpenAI GPT-4o to generate concise email subject lines through prompt engineering and secure API integration.
"""

# imports

import os
import requests
from dotenv import load_dotenv
from bs4 import BeautifulSoup
from IPython.display import Markdown, display
from openai import OpenAI

# Load environment variables in a file called .env

load_dotenv(override=True)
api_key = os.getenv('OPENAI_API_KEY')

openai = OpenAI()

# Step 1: Create your prompts

system_prompt = "You're an assistant that writes short, relevant email subject lines based on the email content."
user_prompt = """
Hi team,

I hope you're all doing well.
I just wanted to share the updated project timeline for the Q3 release. We had to make some adjustments due to unexpected delays in the backend integration, but we're still on track to meet the overall goals.

Please find the revised schedule attached. Let me know if you have any questions or need further clarification.
"""

# Step 2: Make the messages list

messages = [
    {"role": "system", "content": system_prompt},
    {"role": "user", "content": user_prompt}
] # fill this in

# Step 3: Call OpenAI

response = openai.chat.completions.create(
        model = "gpt-4o-mini",
        messages = messages
    )
# Step 4: print the result

print(response.choices[0].message.content)