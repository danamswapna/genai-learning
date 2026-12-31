from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage,SystemMessage,AIMessage
from dotenv import load_dotenv

load_dotenv()
model=ChatOpenAI(model="gpt-4o-mini")

message=[HumanMessage("what is machine learning in simple words"),
SystemMessage("you are a teacher"),

]
result=model.invoke(message)
message.append(AIMessage(result.content))
print(message)