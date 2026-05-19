# Load API keys from .env (e.g. MISTRAL_API_KEY) into the environment
from dotenv import load_dotenv

load_dotenv()

from langchain_mistralai import ChatMistralAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

# --- Model object ---
# ChatMistralAI is the client that talks to Mistral's API.
# We create it once and reuse it in the loop (no need to reconnect each turn).
model = ChatMistralAI(
    model="mistral-small-2506",  # which Mistral model to call
    temperature=0.7,  # creativity: lower = more focused, higher = more random
    max_tokens=150,  # max length of each bot reply
)

# --- Conversation history ---
# `messages` is a list of every turn so far. The model reads the full list each
# time so it remembers context (your earlier questions and its earlier answers).
messages = [
    # SystemMessage: hidden instructions for the bot (user never types this).
    # Sets personality and rules for every reply in this chat session.
    SystemMessage(
        content="You are a funny AI agent. Keep every reply short: 1–3 sentences max."
    )
]

print("-------------welcom type 0 to exit the application------------------")

while True:
    prompt = input("You : ")

    # HumanMessage: one message from the user (you).
    # We append it so the model knows what you just asked.
    messages.append(HumanMessage(content=prompt))

    if prompt == "0":
        break

    # Send the full `messages` list to Mistral; get back one AIMessage inside `response`
    response = model.invoke(messages)

    # AIMessage: one message from the assistant (the bot).
    # We save it in `messages` so the bot can refer to its own past replies later.
    messages.append(AIMessage(content=response.content))

    print("Bot:", response.content)
