import argparse
import os
import shutil
import pdfplumber
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.document_loaders import TextLoader
from langchain.schema import Document
from langchain_chroma import Chroma
from langchain_community.vectorstores.chroma import Chroma
from get_embeddings import get_embedding_function

CHROMA_PATH = "chroma_store"
DATA_PATH = "data"

def main():

    # Check if the database should be cleared (using the --clear flag).
    parser = argparse.ArgumentParser()
    parser.add_argument("--reset", action="store_true", help="Reset the database.")
    args = parser.parse_args()
    if args.reset:
        print("✨ Clearing Database")
        clear_database()

    # Create (or update) the data store.
    documents = load_documents_with_tables()
    print(f"You have {len(documents)} documents")
    print(f"You have {len(documents[0].page_content)} characters in the first document")
    chunks = split_documents(documents)
    num_total_characters = sum([len(x.page_content) for x in chunks])
    print(f"Now you have {len(chunks)} chunks that have an average of {num_total_characters / len(chunks):,.0f} characters (smaller pieces)")
    add_to_chroma(chunks)

def load_documents_with_tables():
    documents = []
    for filename in os.listdir(DATA_PATH):
        if filename.endswith(".pdf"):
            path = os.path.join(DATA_PATH, filename)
            with pdfplumber.open(path) as pdf:
                for i, page in enumerate(pdf.pages):
                    text = page.extract_text() or ""
                    table = page.extract_table()
                    if table:
                        table_text = "\n".join(
                            ["\t".join(cell if cell is not None else "" for cell in row) for row in table if row]
                        )
                        full_text = text + "\n" + table_text if text else table_text
                    else:
                        full_text = text
                    documents.append(Document(
                        page_content=full_text,
                        metadata={"source": filename, "page": i+1}
                    ))
    return documents


def split_documents(documents):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=200,
        length_function=len,
        separators=["\n### ", "\n## ", "\n", ".", "!", "?", ",", " ", ""],
    )
    return text_splitter.split_documents(documents)


def add_to_chroma(chunks):
    # Load the existing database.
    db = Chroma(
        persist_directory=CHROMA_PATH, embedding_function=get_embedding_function()
    )

    # Calculate Page IDs.
    chunks_with_ids = calculate_chunk_ids(chunks)

    # Add or Update the documents.
    existing_items = db.get(include=[])  # IDs are always included by default
    existing_ids = set(existing_items["ids"])
    print(f"Number of existing documents in DB: {len(existing_ids)}")

    # Only add documents that don't exist in the DB.
    new_chunks = []
    for chunk in chunks_with_ids:
        if chunk.metadata["id"] not in existing_ids:
            new_chunks.append(chunk)

    if len(new_chunks):
        print(f"👉 Adding new documents: {len(new_chunks)}")
        new_chunk_ids = [chunk.metadata["id"] for chunk in new_chunks]
        db.add_documents(new_chunks, ids=new_chunk_ids)
        db.persist() # deprecated
    else:
        print("✅ No new documents to add")


def calculate_chunk_ids(chunks):

    # This will create IDs like "data/SAP_sustainability_report_2022.pdf:6:2"
    # Page Source : Page Number : Chunk Index

    last_page_id = None
    current_chunk_index = 0

    for chunk in chunks:
        source = chunk.metadata.get("source")
        page = chunk.metadata.get("page")
        current_page_id = f"{source}:{page}"

        # If the page ID is the same as the last one, increment the index.
        if current_page_id == last_page_id:
            current_chunk_index += 1
        else:
            current_chunk_index = 0

        # Calculate the chunk ID.
        chunk_id = f"{current_page_id}:{current_chunk_index}"
        last_page_id = current_page_id

        # Add it to the page meta-data.
        chunk.metadata["id"] = chunk_id

    return chunks


def clear_database():
    if os.path.exists(CHROMA_PATH):
        shutil.rmtree(CHROMA_PATH)


if __name__ == "__main__":
    main()
    
