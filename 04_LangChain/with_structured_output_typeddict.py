from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from typing import TypedDict,Annotated,Optional,Literal

load_dotenv()
model=ChatOpenAI(model="gpt-4.1")

#schema
class Review(TypedDict):
  key_themes:Annotated[list[str],"write down all the key themes discussed in the review in a list"]
  summary:Annotated[str,"a brief summary of the review"]
  sentiment:Annotated[Literal["pos","neg"],"return sentiment of the review either negstive,positive or neutral"]
  pros:Annotated[Optional[list[str]],"write down all the pros inside a list"]
  cons:Annotated[Optional[list[str]],"write down all the cons inside a list"]



structured_model=model.with_structured_output(Review)

result=structured_model.invoke("""the hardware is great,but the software feels bloated.there are too many pre-installed apps that i can't remove.Also,the UI looks outdated compared to other brands.Hoping for a software update to fix this.""")

print(result.keys())