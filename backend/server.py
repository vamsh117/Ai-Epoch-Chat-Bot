from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
import os
import shutil

from langchain_ollama import OllamaLLM
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from ollama import chat

app = FastAPI()

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# LLM
llm = OllamaLLM(model="mistral")

# Load PDF
documents = []
data_path = "../data"

for file in os.listdir(data_path):
    if file.endswith(".pdf"):
        loader = PyPDFLoader(os.path.join(data_path, file))
        documents.extend(loader.load())

embedding = HuggingFaceEmbeddings()
db = Chroma.from_documents(documents, embedding)

class Query(BaseModel):
    question: str

# Chat API
@app.post("/chat")
def chat_api(query: Query):
    docs = db.similarity_search(query.question, k=2)
    context = "\n".join([doc.page_content for doc in docs])

    prompt = f"""
You are a customer support assistant.

Context:
{context}

User: {query.question}
"""

    response = llm.invoke(prompt)
    return {"response": response}

# Image API
@app.post("/analyze-image")
async def analyze_image(file: UploadFile = File(...)):
    folder = "../uploads"
    os.makedirs(folder, exist_ok=True)

    file_path = os.path.join(folder, file.filename)

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    response = chat(
        model="llava",
        messages=[
            {
                "role": "user",
                "content": "Explain this image and check if it relates to refund or purchase proof",
                "images": [file_path],
            }
        ],
    )

    return {"response": response["message"]["content"]}

@app.get("/")
def home():
    return {"message": "Server running"}
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="0.0.0.0", port=int(os.environ.get("PORT", 8000)), reload=True)