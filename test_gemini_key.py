"""Quick manual check that the Gemini key in .env works. Not part of the test suite."""

import os

from dotenv import load_dotenv
from google import genai

load_dotenv()
key = os.environ.get("GEMINI_API_KEY") or os.environ.get("NEWGEN_GEMINI_API_KEY", "")
if not key:
    raise SystemExit("Set GEMINI_API_KEY in .env first.")

try:
    client = genai.Client(api_key=key)
    response = client.models.generate_content(
        model=os.environ.get("NEWGEN_GEMINI_MODEL", "gemini-2.5-flash"),
        contents="Say hi",
    )
    print("Success:", response.text)
except Exception as e:
    print("Error:", str(e))
