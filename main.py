import os
import re
import chromadb
from dotenv import load_dotenv
from openai import OpenAI
from chromadb.utils import embedding_functions


#TODO 1. LETTURA DEI DOCUMENTI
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


#TODO 2. OPEN AI EMBEDDINGS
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

# print(collection.get())


#? VECTOR SIMILARITY
# user_question = "mi serve qualcuno per promuovere il mio prodotto"
user_question = "mi serve qualcuno per mettere in sicurezza il mio sito web"

results = collection.query(
    query_texts=[user_question],
    n_results = 1
)

# print(results)


#? PROMPT CON IL CONTESTO
context = f"CONTESTO: nome file {results['metadatas'][0][0]['source']} ecco il paragrafo piu' significativo: {results['documents'][0][0]} ricorda sempre di menzionare il candidato all'inizio e i dati personali alla fine per il contatto, ti lascio tutto qui: {results['metadatas'][0][0]['info']}"

# print(context)

prompt = f"""Dato il seguente contesto {context} rispondi alla domanda dell'utente {user_question} 
spiegando che nel file individuato c'e' il profilo piu' adatto. 
Argomenta la scelta utilizzando il contenuto del testo individuato nel contesto
"""

# print(prompt)


#TODO 3. UTILIZZIAMO IL MODELLO DI LINGUAGGIO
completion = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[
        {
            "role": "developer", # prima si chiamava "system" prompt
            "content": "Sei un assistente HR, specializzato nella ricerca di profili professionali"},
        {
            "role": "user",
            "content": prompt
        }
    ]
)

print(completion.choices[0].message.content)