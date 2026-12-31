
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser, PydanticOutputParser
from langchain_core.runnables import RunnableBranch, RunnableLambda
from pydantic import BaseModel, Field
from typing import Literal
from dotenv import load_dotenv

load_dotenv()

# Initialize model
model = ChatOpenAI(model='gpt-4.1')

# String output parser
parser = StrOutputParser()

# Define Pydantic schema
class Feedback(BaseModel):
    sentiment: Literal['positive', 'negative'] = Field(
        description='Give the sentiment of the feedback'
    )

# Pydantic output parser
parser2 = PydanticOutputParser(pydantic_object=Feedback)

# Classification prompt
prompt1 = PromptTemplate(
    template="""Classify the sentiment of the following feedback
    into 'positive' or 'negative':
    {feedback}
    {format_instruction}""",
    input_variables=['feedback'],
    partial_variables={
        'format_instruction': parser2.get_format_instructions()
    }
)

# Classifier chain
classifier_chain = prompt1 | model | parser2

# Positive feedback prompt
prompt2 = PromptTemplate(
    template='Write an appropriate response to this positive feedback:\n{feedback}',
    input_variables=['feedback']
)

# Negative feedback prompt
prompt3 = PromptTemplate(
    template='Write an appropriate response to this negative feedback:\n{feedback}',
    input_variables=['feedback']
)

# Conditional branching
branch_chain = RunnableBranch(
    (lambda x: x.sentiment == 'positive', prompt2 | model | parser),
    (lambda x: x.sentiment == 'negative', prompt3 | model | parser),
    RunnableLambda(lambda x: "Could not find sentiment")
)

# Final chain
final_chain = classifier_chain | branch_chain

result = final_chain.invoke({'feedback': 'this is a beautiful phone'})

print(result)

# Display chain diagram
final_chain.get_graph().print_ascii()
