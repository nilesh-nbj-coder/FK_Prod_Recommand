import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    ASTRA_DB_API_ENDPOINT=os.getenv("ASTRA_DB_API_ENDPOINT")
    ASTRA_DB_APPLICATION_TOKEN=os.getenv("ASTRA_DB_APPLICATION_TOKEN")
    ASTRA_DB_KEYSPACE=os.getenv("ASTRA_DB_KEYSPACE")
    OPENAI_API_KEY=os.getenv("OPENAI_API_KEY")
    OPENAI_EMBEDDINGS_MODEL="text-embedding-3-small"
    OPENAI_MODEL="gpt-4o-mini"