from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableSequence,RunnableParallel,RunnablePassthrough,RunnableLambda,RunnableBranch

from dotenv import load_dotenv

load_dotenv()
prompt1=PromptTemplate(
  template='write a detailed report on {topic}',
  input_variable=['topic']
)
prompt2=PromptTemplate(
  template='summarize the following test \n {text}',
  input_variable=['text']
)
model=ChatOpenAI(model="gpt-4o-mini")
parser=StrOutputParser()
report_gen_chain=RunnableSequence(prompt1,model, parser)
branch_chain=RunnableBranch(
  (lambda x:len(x.split())>500, RunnableSequence(prompt2,model,parser)),
  RunnablePassthrough()
)
final_chain=RunnableSequence(report_gen_chain)
print(final_chain.invoke({'topic':'Russia vs Ukraine'}))