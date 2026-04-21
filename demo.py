


#### Project ####

import streamlit as st
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv

# Load env
load_dotenv()

# Page config
st.set_page_config(page_title="AI Email Generator", page_icon="📧")

st.title("📧 Professional Email Generator")
st.write("Generate professional emails using AI")

# Input
topic = st.text_input("Enter your email topic:")

# Button
generate = st.button("Generate Email")

# Model setup
llm = HuggingFaceEndpoint(
    repo_id="openai/gpt-oss-120b:groq",
    task="text-generation",
    max_new_tokens=500,
    temperature=0.5
)

model = ChatHuggingFace(llm=llm)

parser = JsonOutputParser()

# Prompt
prompt = PromptTemplate(
    input_variables=["topic"],
    template="""
Write a professional email.

Topic: {topic}

Return output in JSON format like:
{{
  "subject": "your subject here",
  "body": "your email body here"
}}
"""
)

# Chain
chain = prompt | model | parser

# Action
if generate and topic:
    with st.spinner("Generating email..."):
        try:
            result = chain.invoke({"topic": topic})

            st.subheader("📌 Subject")
            st.write(result["subject"])

            st.subheader("✉️ Body")
            st.write(result["body"])

        except Exception as e:
            st.error(f"Error: {e}")