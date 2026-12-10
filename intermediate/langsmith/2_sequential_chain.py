import os
from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

os.environ["LANGCHAIN_PROJECT"]="Sequential llm app"

load_dotenv()

prompt1 = PromptTemplate(
    template='Generate a detailed report on {topic}',
    input_variables=['topic']
)

prompt2 = PromptTemplate(
    template='Generate a 5 pointer summary from the following text \n {text}',
    input_variables=['text']
)

api=os.getenv("GROQ_API_KEY")
model = ChatGroq(
    api_key=api,
    model="openai/gpt-oss-20b",
    temperature=0.25
)

parser = StrOutputParser()

chain = prompt1 | model | parser | prompt2 | model | parser

config={
    "run_name":"seq llm call",
    "tags":["seq llm ","report generation","summary"],
    "metadata":{"model":"openai/gpt-oss-20b","model_temp":"0.25"}
}

result = chain.invoke({'topic': 'Unemployment in Bangladesh'},config=config)

print(result)
