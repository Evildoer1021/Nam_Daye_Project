import time
from typing import Literal

from google import genai
from pydantic import BaseModel, Field

from dotenv import load_dotenv

MODEL = "models/gemini-3.6-flash"   
MAX_CHARS = 2000            

PROMPT = """You are an expert at analyzing the sentiment of text written by a software developer
to an AI coding assistant. Rate the sentiment of the developer's message:

- extremely negative: intense frustration, anger, or strong criticism
- negative: mild dissatisfaction, disapproval, or correction
- neutral: objective, factual, or a plain new request with no clear emotion
- positive: mild satisfaction or appreciation
- extremely positive: strong enthusiasm, praise, or gratitude

Ignore pasted code and error messages; judge only the human-written words.

Developer's message:
\"\"\"{message}\"\"\"
"""

# Numeric scores, as in the paper (used later for averages and plots)
SCORES = {"extremely negative": -1.0, "negative": -0.5, "neutral": 0.0,
          "positive": 0.5, "extremely positive": 1.0}


class SentimentLabel(BaseModel):
    reason: str = Field(description="One sentence explaining the rating.")
    sentiment: Literal["extremely negative", "negative", "neutral",
                       "positive", "extremely positive"]


_client = None


def _get_client():
    global _client
    if _client is None:
        _client = genai.Client()  
    return _client


def label(message, retries=3):
    """Label one message. Returns a SentimentLabel, or None if every attempt failed."""
    text = str(message)[:MAX_CHARS]
    for attempt in range(retries):
        try:
            response = _get_client().models.generate_content(
                model=MODEL,
                contents=PROMPT.format(message=text),
                config={
                    "response_mime_type": "application/json",
                    "response_json_schema": SentimentLabel.model_json_schema(),
                },
            )
            return SentimentLabel.model_validate_json(response.text)
        except Exception as e:                     # rate limit, network, bad output...
            wait = 2 ** attempt * 5
            print(f"  error ({e}); retrying in {wait}s")
            time.sleep(wait)
    return None


if __name__ == "__main__":
    # quick test: python sentiment.py
    for msg in ["perfect, thanks!", "that still throws a KeyError, fix it", "now add tests"]:
        print(msg, "->", label(msg))