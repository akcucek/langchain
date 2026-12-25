from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

import streamlit as st

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash")

st.header("Research Assistant")

user_input = st.text_input("Enter your Prompt")

if st.button("Summarize"):
    result = model.invoke(user_input)
    st.write(result)
