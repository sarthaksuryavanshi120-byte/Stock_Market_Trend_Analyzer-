from dotenv import load_dotenv
import os

dotenv_path = r"D:\sentiment_analyzer\.env"
load_dotenv(dotenv_path)

print("Loaded NEWSAPI_KEY:", os.getenv("NEWSAPI_KEY"))
