
import os
import requests
from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise RuntimeError("GEMINI_API_KEY is missing from .env")

url = "https://generativelanguage.googleapis.com/v1beta/models"

response = requests.get(
    url,
    params={"key": API_KEY},
    timeout=30
)

print("HTTP status:", response.status_code)

if response.status_code != 200:
    print(response.text[:1500])
    raise SystemExit(1)

models = response.json().get("models", [])

print("\nAvailable Gemini models supporting generateContent:\n")

for model in models:
    methods = model.get("supportedGenerationMethods", [])

    if "generateContent" in methods:
        print(model.get("name"))
