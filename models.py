#models.py
from langsmith import traceable
import os
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.embeddings.dashscope import DashScopeEmbeddings
from langchain_ollama import OllamaEmbeddings
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

def get_chat_model():
    return ChatOpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_BASE_URL"),
    model=os.getenv("CHAT_MODEL"))

# def get_vector_model():
#     return DashScopeEmbeddings(
#     dashscope_api_key=os.getenv("OPENAI_API_KEY"),
#     model=os.getenv("VECTOR_MODEL"))

def get_vector_model():
    return OllamaEmbeddings(
        base_url=os.getenv("VECTOR_BASE_URL"),
        model=os.getenv("VECTOR_MODEL"))
