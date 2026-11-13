"""Print the models available to your Groq key (used to pick A1/A2/B in config.json)."""
import os, requests
from .backends import load_env

load_env()
r = requests.get("https://api.groq.com/openai/v1/models",
                 headers={"Authorization": f"Bearer {os.environ['GROQ_API_KEY']}"}, timeout=30)
for m in sorted(x["id"] for x in r.json()["data"]):
    print(m)
