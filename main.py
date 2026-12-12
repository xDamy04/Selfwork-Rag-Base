import os
import re
import chromadb
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()


# def estrai_info_con_openai(testo):
