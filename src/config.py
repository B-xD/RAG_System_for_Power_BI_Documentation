# config.py
import os
from pathlib import Path
from dotenv import load_dotenv
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
# ========= OpenAI =========
    OPENAI_API_KEY: str 
    BASE_URL: str

    EMBEDDING_MODEL: str
    CHAT_MODEL: str 

    ENCODING_NAME: str

    # ========= Paths =========
    PDF_PATH: str = "data/"
    VECTOR_DB_DIR: str = "vector_db/powerBI_db"

    # ========= Chunking =========
    CHUNK_SIZE: int = 512 
    CHUNK_OVERLAP: int = 12

    # ========= Retrieval =========
    TOP_K: int = 10

    class Config: 
        env_file = ".env" 


settings = Settings()

