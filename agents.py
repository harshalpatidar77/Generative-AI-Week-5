from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate 
# Load environment variables
load_dotenv() 
# LLM
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
) 
prompt = ChatPromptTemplate.from_template(
    """
    You are a helpful AI assistant. 
    Question: {question} 
    Answer:
    """
)
chain = prompt | llm 
response = chain.invoke(
    {"question": "What is Generative AI?"}
) 
print(response.content)  