import os
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
N8N_WEBHOOK_URL = os.getenv("N8N_WEBHOOK_URL")
PDF_STORAGE = "pdfs"
os.makedirs(PDF_STORAGE, exist_ok=True)