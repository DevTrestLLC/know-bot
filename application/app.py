import streamlit as st
from langchain.vectorstores.chroma import Chroma
from langchain.prompts import ChatPromptTemplate
from langchain_community.llms.ollama import Ollama
from get_embeddings import get_embedding_function
from query_data import *

CHROMA_PATH = "chroma_store"


def main():
    # Set up the Streamlit interface
    st.title("Talk with  Deep Document Document ")
    
    st.markdown("""
    <span style="color:green;">
    **Disclaimer:** Doc AI is under process. Currently you can only talk with:
    <ol>
        <li>Document 1 </li>
        <li>Document 2</li>
        <li>Document 2</li>
    </ol>
    </span>
""", unsafe_allow_html=True)

    st.write("Enter your query below:")

    # Input for user query
    query_text = st.text_input("Query Text")
    query_text = query_text.replace('?', '').replace('#', '').replace('!', '').replace('"', '')

    if st.button("Submit"):
        if query_text:
            with st.spinner("Processing..."):
                response = get_answer_from_query(query_text)
                st.success("Done!")
                st.write(response)
        else:
            st.warning("Please enter a query.")


if __name__ == "__main__":
    main()
