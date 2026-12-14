import os
import re
import chromadb
from dotenv import load_dotenv
from openai import OpenAI
from chromadb.utils import embedding_functions


#1. LETTURA DEI DOCUMENTI
load_dotenv()
client = OpenAI()

def estrai_info_con_openai(testo):
    prompt = f"""Estrai le seguenti informazioni dal testo:
    - nome completo
    - email
    - numero di telefono

    Restituisci solo un dizionario JSON nel formato:
    {{"nome": "...", "email": "...", "phone": "..."}}

    Testo: {testo}
    """

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "user", "content": prompt}
        ],
        temperature=0
    )

    return response.choices[0].message.content

documents_dir = "resumes"
documents = []
metadatas = []
ids = []

id = 0

for filename in os.listdir(documents_dir):
    if filename.endswith(".txt"):
        with open(os.path.join(documents_dir, filename), "r") as file:
            chunks = file.read().replace("\n", ".").split("### ")
            for chunk in chunks:
                if not chunk.isspace() and not chunk == "":
                    documents.append(chunk)
                    metadatas.append({"source": filename, "info": chunks[1]})
                    ids.append(str(id))
                    id += 1

# print(len(documents))
# print(metadatas[0:15])


#2. OPEN AI EMBEDDINGS
openai_ef = embedding_functions.OpenAIEmbeddingFunction(
    api_key = os.getenv("OPENAI_API_KEY"),
    model_name = "text-embedding-3-small"
)

chroma_client = chromadb.Client()
collection = chroma_client.get_or_create_collection(
    name = "CVs",
    embedding_function = openai_ef
)

collection.add(
    documents = documents,
    metadatas = metadatas,
    ids = ids
)

print(collection.get())