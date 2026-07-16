from langchain_ollama import ChatOllama
import streamlit as st
from langchain_core.prompts import PromptTemplate

# Load Local Llama Model
model = ChatOllama(
    model="llama3.2",
    temperature=0
)

st.header("Research Tool")

# Research Paper Selection
paper_input = st.selectbox(
    "Select Research Paper Name",
    [
        "Attention Is All You Need",
        "BERT: Pre-training of Deep Bidirectional Transformers",
        "GPT-3: Language Models are Few-Shot Learners",
        "Diffusion Models Beat GANs on Image Synthesis"
    ]
)

# Explanation Style
style_input = st.selectbox(
    "Select Explanation Style",
    [
        "Beginner-Friendly",
        "Technical",
        "Code-Oriented",
        "Mathematical"
    ]
)

# Explanation Length
length_input = st.selectbox(
    "Select Explanation Length",
    [
        "Short (1-2 paragraphs)",
        "Medium (3-5 paragraphs)",
        "Long (detailed explanation)"
    ]
)

# Prompt Template
template = PromptTemplate(
    input_variables=[
        "paper_input",
        "style_input",
        "length_input"
    ],
    template="""
You are an AI Research Assistant.

Your task is to explain the following research paper.

Research Paper:
{paper_input}

Explanation Style:
{style_input}

Explanation Length:
{length_input}

Please include:
1. Main idea of the paper
2. Problem it solves
3. How it works
4. Advantages
5. Applications
6. Conclusion

Make the explanation easy to understand according to the selected style and length.
"""
)

# Generate Summary
if st.button("Summarize"):
    chain = template | model

    result = chain.invoke({
        "paper_input": paper_input,
        "style_input": style_input,
        "length_input": length_input
    })

    st.subheader("Summary")
    st.write(result.content)