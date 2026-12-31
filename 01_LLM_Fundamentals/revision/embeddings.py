from langchain_openai import  OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()
model= OpenAIEmbeddings(model="text-embedding-3-small")
document=["Python is a programming language",
    "Java is an object-oriented language",
    "Machine learning uses data"]
result=model.embed_documents(document)
print(result)