from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
load_dotenv()
llm=ChatOpenAI(model="gpt-4o-mini")


result=llm.invoke("what is the capital of india",temperature=0.1,max_completion_tokens=None)
print(result.content)