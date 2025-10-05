import os
from dotenv import load_dotenv
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, StorageContext,Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore
import chromadb

load_dotenv()

GEMINI_API_KEY = os.getenv('GEMINI_API')


embed_model = HuggingFaceEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")

# load data from directory
documents = SimpleDirectoryReader('./documentation').load_data()


#intitialize chromadb
chroma_client = chromadb.PersistentClient(path="./storage")

#load chroma collection

collection_name = 'div_docs_collection'

try:
    chroma_collection = chroma_client.get_collection(collection_name)
except Exception:
    chroma_collection = chroma_client.create_collection(collection_name)

#wrap chromadb as vecotr store

vector_store  = ChromaVectorStore(chroma_collection)

#create vector index
index = VectorStoreIndex.from_documents(documents,vector_store=vector_store,embed_model=embed_model)

#save storage context for later use
index.storage_context.persist('./storage')

print("Documents index successfully")