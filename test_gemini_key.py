import os
from google import genai

key = "your_gemini_api_key_here"
try:
    client = genai.Client(api_key=key)
    response = client.models.generate_content(
        model="gemini-flash-latest",
        contents="Say hi"
    )
    print("Success:", response.text)
except Exception as e:
    print("Error:", str(e))
