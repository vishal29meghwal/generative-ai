# --- Setup (run once in terminal, from project root) ---
# cd "/Users/vishalmeghwal/Desktop/GENERAIVE AI"
# python3 -m venv .venv
# source .venv/bin/activate
# uv pip install -r requirements.txt
# cp .env.example .env   # then add MISTRAL_API_KEY=... to .env

# 1. Import the helper that reads key/value pairs from your .env file
from dotenv import load_dotenv

# 2. Load variables from .env into the environment (e.g. MISTRAL_API_KEY)
load_dotenv()

# 3. Import Mistral's chat model class from LangChain
from langchain_mistralai import ChatMistralAI

# 4. Create the model client (uses MISTRAL_API_KEY from .env automatically)
model = ChatMistralAI(model="mistral-small-2506", temperature=0)

# 5. Send a message to the model and wait for the reply
response = model.invoke("Tell me a joke about AI")

# 6. Print only the text content of the response (not the full metadata object)
print(response.content)

# --- Run this file (from project root) ---
# source .venv/bin/activate
# python chatmodels/chat.py
