import argparse
from langchain_community.vectorstores.chroma import Chroma
from langchain.prompts import PromptTemplate
from langchain_community.llms.ollama import Ollama
from langchain.chains import RetrievalQA
from sentence_transformers import CrossEncoder
from get_embeddings import get_embedding_function

# --- Configuration ---
CHROMA_PATH = "chroma_store"
EMBED_MODEL = "nomic-embed-text"
LLM_MODEL = "mistral"
RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"
TOP_K_RERANKED = 2

# --- Prompt Template ---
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

# --- Load Embeddings and Vector Store ---
embedding_function = get_embedding_function()
vectorstore = Chroma(persist_directory=CHROMA_PATH, embedding_function=embedding_function)

# --- Retriever ---
retriever = vectorstore.as_retriever(search_type="similarity", k=5)  # Initial k before reranking

# --- Load Reranker ---
reranker = CrossEncoder(RERANKER_MODEL)

# --- Load LLM ---
llm = Ollama(model=LLM_MODEL)

# --- Query Function with Reranker ---
def get_answer_from_query(query: str) -> dict:
    # Step 1: Retrieve documents
    retrieved_docs = retriever.get_relevant_documents(query)

    # Step 2: Prepare pairs for reranking
    pairs = [[query, doc.page_content] for doc in retrieved_docs]

    # Step 3: Predict relevance scores
    scores = reranker.predict(pairs)

    # Step 4: Sort and select top documents
    reranked = sorted(zip(retrieved_docs, scores), key=lambda x: x[1], reverse=True)
    top_docs = [doc for doc, _ in reranked[:TOP_K_RERANKED]]

    # Step 5: Build context
    context = "\n\n".join([doc.page_content for doc in top_docs])
    formatted_prompt = prompt.format(context=context, question=query)

    # Step 6: Get LLM response
    llm_response = llm.invoke(formatted_prompt)

    # Step 7: Return response and source info
    sources = [{
        "filename": doc.metadata.get("source"),
        "page": doc.metadata.get("page", "?")
    } for doc in top_docs]

    return {
        "answer": llm_response,
        "sources": sources
    }

# --- Main Loop ---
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
