from fastapi import FastAPI
from dotenv import load_dotenv
import os
from llama_index.core import StorageContext, load_index_from_storage
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.gemini import Gemini

# Load .env file
load_dotenv()

GEMINI_API_KEY = os.getenv('GEMINI_API')

# Configure LlamaIndex global settings
Settings.embed_model = HuggingFaceEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")

# Use Gemini instead of OpenAI
Settings.llm = Gemini(api_key=GEMINI_API_KEY, model="gemini-2.5-flash")

# Initialize FastAPI
app = FastAPI()

# Load precomputed index
storage_context = StorageContext.from_defaults(persist_dir="./storage")
index = load_index_from_storage(storage_context)

# Query engine
query_engine = index.as_query_engine()

@app.get("/")
async def root():
    return {"message": "Developer Documentation Chatbot is running"}

@app.get("/query/")
async def query_docs(question: str):
    response = query_engine.query(question)
    return {"response": str(response)}