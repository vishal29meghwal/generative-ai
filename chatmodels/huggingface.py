from dotenv import load_dotenv

load_dotenv()

from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

# Create the underlying LLM (needs HUGGINGFACEHUB_API_TOKEN in .env)
llm = HuggingFaceEndpoint(repo_id="deepseek-ai/DeepSeek-R1")

# Wrap it as a chat model
model = ChatHuggingFace(llm=llm)

response = model.invoke("who are you?")
print(response.content)
