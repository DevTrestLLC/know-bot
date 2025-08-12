import argparse
from langchain_community.vectorstores.chroma import Chroma
from langchain.prompts import ChatPromptTemplate, PromptTemplate
from langchain.chains import RetrievalQA
from langchain_community.llms.ollama import Ollama
from get_embeddings import get_embedding_function

CHROMA_PATH = "chroma_store"

PROMPT_TEMPLATE = """
You are an AI assistant providing information about the Documents related to Topic.
Use the information contained in the provided documents to answer the user's query.

Context:
{context}

Question:
{question}

Answer:
Provide a concise and accurate answer using only the context above. If the answer is not in the documents, say: "The answer is not available in the provided documents."

Constraints:
* Be concise.
* Cite document names or pages if possible.
* Do not add any information that is not present in the document.
* Maintain a professional tone.
* If the query is about a list, try to provide a list.
* If the query asks for the meaning of an acronym, refer to the list of acronyms in the Stakeholder Engagement Plan[cite: 759]

Sample Q&A:
**User Query:** what is openness and life cycle approch in Methodology?
**Answer:**  stakeholder consultations for the project(s) will be arranged during the whole life cycle, carried out in an open manner, free of external manipulation, interference, coercion or intimidation

**User Query:** what are timelines?
**Answer:**  The frequency of stakeholder engagement will vary across the project activities (quarterly, bi-annual or annual), depending on the nature/pace of the activity design/implementation, its social and environmental risk and impact and its relevance to the stakeholders. As consultations are held with stakeholders these timelines will be ascertained accordingly when the SEP is reviewed and updated following project effectiveness

"""

prompt = PromptTemplate(
    template=PROMPT_TEMPLATE,
    input_variables=["context", "question"]
)

# --- Configuration ---
CHROMA_PATH = "chroma_store"  # Folder where you persisted your vector store
EMBED_MODEL = "nomic-embed-text"  # Or whatever model you used
LLM_MODEL = "mistral"  # Example: "llama3", "mistral", etc.

# --- Load Embedding and Vector Store ---
embedding_function = get_embedding_function()
vectorstore = Chroma(persist_directory=CHROMA_PATH, embedding_function=embedding_function)

# --- Set up Retriever ---
retriever = vectorstore.as_retriever(search_type="similarity", k=2)

# --- Set up LLM and RetrievalQA Chain ---s
llm = Ollama(model=LLM_MODEL)
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    chain_type="stuff",
    chain_type_kwargs={"prompt": prompt},
    return_source_documents=True
)


# --- Query Function ---
def get_answer_from_query(query: str) -> dict:
    result = qa_chain(query)

    sources = []
    for doc in result["source_documents"]:
        source_info = {
            "filename": doc.metadata.get("source"),
            "page": doc.metadata.get("page", "?")
        }
        sources.append(source_info)

    return {
        "answer": result["result"],
        "sources": sources
    }


if __name__ == "__main__":
    while True:
        user_query = input("Ask a question (or type 'exit'): ")
        if user_query.lower() == "exit":
            break
        output = get_answer_from_query(user_query)
        print("\nAnswer:\n", output["answer"])
        print("\nSources:")
        for src in output["sources"]:
            print(f"- {src['filename']} (page {src['page']})")