from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash", temperature=1.5)

response = llm.invoke("Suggest me 5 Indian male names.")
print(response.content)