"""
Project Summary:
This Python-based web application combines web scraping and AI to generate a company brochure using information from the organization's website. 
It offers an interactive UI built with Gradio where users can input a company name and URL, and receive a real-time AI-generated summary of the company's offerings.

Key Features:
1. Scrapes company websites using BeautifulSoup to extract textual content and hyperlinks.
2. Uses OpenAI's GPT-4o-mini model to generate brochure-style content, including company culture, customers, and career information.
3. Leverages OpenAI's streaming API to progressively display the AI-generated brochure content for a smooth user experience.
4. Provides an intuitive interface with Gradio for easy user input and output display.
5. Manages environment variables securely using dotenv to handle API keys.

Technologies Used:
- Web scraping: requests, BeautifulSoup
- AI integration: OpenAI GPT-4o-mini (streaming)
- UI framework: Gradio
- Environment management: python-dotenv
"""

import os
import requests
import json
from typing import List
from dotenv import load_dotenv
from bs4 import BeautifulSoup
from openai import OpenAI
import gradio as gr # gradio for UI


# Constants
load_dotenv(override=True)
api_key = os.getenv('OPENAI_API_KEY')
MODEL = 'gpt-4o-mini'
headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/117.0.0.0 Safari/537.36"
}
openai = OpenAI()

# System prompt
system_prompt = (
    "You are an assistant that analyzes the contents of several relevant pages from a company website "
    "and creates a short brochure about the company for prospective customers, investors and recruits. Respond in markdown. "
    "Include details of company culture, customers and careers/jobs if you have the information."
)

# Classes
class Website:
    """
    A utility class to represent a Website that we have scraped, now with links.
    """

    def __init__(self, url):
        self.url = url
        response = requests.get(url, headers=headers)
        self.body = response.content
        soup = BeautifulSoup(self.body, 'html.parser')
        self.title = soup.title.string if soup.title else "No title found"
        if soup.body:
            for irrelevant in soup.body(["script", "style", "img", "input"]):
                irrelevant.decompose()
            self.text = soup.body.get_text(separator="\n", strip=True)
        else:
            self.text = ""
        links = [link.get('href') for link in soup.find_all('a')]
        self.links = [link for link in links if link]

    def get_contents(self):
        return f"Webpage Title:\n{self.title}\nWebpage Contents:\n{self.text}\n\n"

    link_system_prompt = (
        "You are provided with a list of links found on a webpage. "
        "You are able to decide which of the links would be most relevant to include in a brochure about the company, "
        "such as links to an About page, or a Company page, or Careers/Jobs pages.\n"
        "You should respond in JSON as in this example:\n"
        "{\n"
        '    "links": [\n'
        '        {"type": "about page", "url": "https://full.url/goes/here/about"},\n'
        '        {"type": "careers page", "url": "https://another.full.url/careers"}\n'
        "    ]\n"
        "}"
    )

# Functions
def validate_api_key():
    """
    Validates the API key to ensure it is properly set.
    """
    if api_key and api_key.startswith('sk-proj-') and len(api_key) > 10:
        print("API key looks good so far")
    else:
        print("There might be a problem with your API key")

def get_links_user_prompt(website):
    """
    Generates a user prompt to extract relevant links from a website.
    """
    user_prompt = f"Here is the list of links on the website of {website.url} - "
    user_prompt += (
        "please decide which of these are relevant web links for a brochure about the company, respond with the full https URL in JSON format. "
        "Do not include Terms of Service, Privacy, email links.\n"
    )
    user_prompt += "Links (some might be relative links):\n"
    user_prompt += "\n".join(website.links)
    return user_prompt

def get_links(url):
    """
    Extracts relevant links from a website using the OpenAI model.
    """
    website = Website(url)
    response = openai.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": Website.link_system_prompt},
            {"role": "user", "content": get_links_user_prompt(website)},
        ],
        response_format={"type": "json_object"},
    )
    result = response.choices[0].message.content
    return json.loads(result)

def get_all_details(url):
    """
    Scrapes the landing page and other relevant pages to gather details for the brochure.
    """
    result = "Landing page:\n"
    result += Website(url).get_contents()
    links = get_links(url)
    print("Found links:", links)
    for link in links["links"]:
        result += f"\n\n{link['type']}\n"
        result += Website(link["url"]).get_contents()
    return result

def get_brochure_user_prompt(company_name, url):
    """
    Generates a user prompt to create a brochure for the company.
    """
    user_prompt = f"You are looking at a company called: {company_name}\n"
    user_prompt += (
        f"Here are the contents of its landing page and other relevant pages; use this information to build a short brochure of the company in markdown.\n"
    )
    user_prompt += get_all_details(url)
    user_prompt = user_prompt[:5_000]  # Truncate if more than 5,000 characters
    return user_prompt

def stream_brochure(company_name, url):
    """
    Streams the brochure content generated by the OpenAI model.
    """
    stream = openai.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": get_brochure_user_prompt(company_name, url)},
        ],
        stream=True,
    )

    result = ""
    for chunk in stream:
        result += chunk.choices[0].delta.content or ""
        yield result


# Main function
def main():
    """
    Orchestrates the execution of the program.
    """
    validate_api_key()
    
    view = gr.Interface(
    fn=stream_brochure,
    inputs=[
        gr.Textbox(label="Company Name:"),
        gr.Textbox(label="URL:"),
    ],
    outputs=[gr.Markdown(label="Response:")],
    flagging_mode="never"
    )   
    view.launch()

# Entry point
if __name__ == "__main__":
    main()