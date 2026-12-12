import os
import re
import chromadb
from dotenv import load_dotenv
from openai import OpenAI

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
print(metadatas[0:15])