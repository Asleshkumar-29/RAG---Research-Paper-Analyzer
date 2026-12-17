from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import Chroma
from langchain_core.runnables import RunnablePassthrough
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

import os
import tempfile
import uuid
import pandas as pd
import re
import time
import chromadb


def clean_filename(filename):
    """
    Remove "(number)" pattern and sanitize filename for Chroma collection naming.
    """
    new_filename = re.sub(r'\s\(\d+\)', '', filename)
    new_filename = re.sub(r'[^a-zA-Z0-9_-]', '_', new_filename)
    return new_filename[:60]


def get_pdf_text(uploaded_file):
    """
    Load a PDF document from an uploaded Streamlit file and return a list of Document objects.
    """
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
    try:
        input_file = uploaded_file.getvalue()
        temp_file.write(input_file)
        temp_file.close()

        loader = PyPDFLoader(temp_file.name)
        documents = loader.load()
        return documents
    finally:
        if os.path.exists(temp_file.name):
            os.unlink(temp_file.name)


def split_document(documents, chunk_size, chunk_overlap):
    """
    Split documents into smaller overlapping text chunks.
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", " "]
    )
    return text_splitter.split_documents(documents)


def get_embedding_function(api_key):
    """
    Return a GoogleGenerativeAIEmbeddings instance using gemini-embedding-001.
    """
    return GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        api_key=api_key
    )


"""
def create_vectorstore(chunks, embedding_function, file_name, vector_store_path="db"):
    """
'''
    Create and persist a deduplicated Chroma vector store from text chunks.
    '''
"""
    ids = [str(uuid.uuid5(uuid.NAMESPACE_DNS, doc.page_content)) for doc in chunks]

    unique_ids = set()
    unique_chunks = []
    chunk_ids = []

    for chunk, doc_id in zip(chunks, ids):
        if doc_id not in unique_ids:
            unique_ids.add(doc_id)
            unique_chunks.append(chunk)
            chunk_ids.append(doc_id)

    vectorstore = Chroma.from_documents(
        documents=unique_chunks,
        collection_name=clean_filename(file_name),
        embedding=embedding_function,
        ids=chunk_ids,
        persist_directory=vector_store_path
    )
    return vectorstore


def create_vectorstore_from_texts(documents, api_key, file_name):
    '''
    Split documents, initialize Gemini embeddings, and build a Chroma vector store.
    '''
    docs = split_document(documents, chunk_size=1000, chunk_overlap=200)
    embedding_function = get_embedding_function(api_key)
    vectorstore = create_vectorstore(docs, embedding_function, file_name)
    return vectorstore
"""

def create_vectorstore(chunks, embedding_function, file_name, vector_store_path="db"):
    """
    Create and persist a deduplicated Chroma vector store in rate-limit-safe batches.
    """
    ids = [str(uuid.uuid5(uuid.NAMESPACE_DNS, doc.page_content)) for doc in chunks]

    unique_ids = set()
    unique_chunks = []
    chunk_ids = []

    for chunk, doc_id in zip(chunks, ids):
        if doc_id not in unique_ids:
            unique_ids.add(doc_id)
            unique_chunks.append(chunk)
            chunk_ids.append(doc_id)

    collection_name = clean_filename(file_name)

    # Process in small batches (15 chunks ~ 7,500 tokens) to stay under the 30,000 TPM free-tier limit
    batch_size = 15
    vectorstore = None

    for i in range(0, len(unique_chunks), batch_size):
        batch_chunks = unique_chunks[i:i + batch_size]
        batch_ids = chunk_ids[i:i + batch_size]

        if vectorstore is None:
            vectorstore = Chroma.from_documents(
                documents=batch_chunks,
                collection_name=collection_name,
                embedding=embedding_function,
                ids=batch_ids,
                persist_directory=vector_store_path
            )
        else:
            vectorstore.add_documents(documents=batch_chunks, ids=batch_ids)

        # Pause between batches if more chunks remain
        if i + batch_size < len(unique_chunks):
            time.sleep(15)

    return vectorstore


def create_vectorstore_from_texts(documents, api_key, file_name, vector_store_path="db"):
    """
    Reuse an existing Chroma collection if already embedded; otherwise split and embed safely.
    """
    collection_name = clean_filename(file_name)
    embedding_function = get_embedding_function(api_key)

    # Check if this PDF is already saved in ./db so we spend 0 embedding tokens on reload
    if os.path.exists(vector_store_path):
        client = chromadb.PersistentClient(path=vector_store_path)
        existing_collections = [c.name for c in client.list_collections()]
        if collection_name in existing_collections:
            return Chroma(
                persist_directory=vector_store_path,
                embedding_function=embedding_function,
                collection_name=collection_name
            )

    docs = split_document(documents, chunk_size=2000, chunk_overlap=200)
    return create_vectorstore(docs, embedding_function, file_name, vector_store_path)

def load_vectorstore(file_name, api_key, vectorstore_path="db"):
    
    """
    Load a previously saved Chroma vector store from disk.
    """
    embedding_function = get_embedding_function(api_key)
    return Chroma(
        persist_directory=vectorstore_path,
        embedding_function=embedding_function,
        collection_name=clean_filename(file_name)
    )


PROMPT_TEMPLATE = """
You are an assistant for question-answering tasks.
Use the following pieces of retrieved context to answer
the question. If you don't know the answer, say that you
don't know. DON'T MAKE UP ANYTHING.

{context}

---

Answer the question based on the above context: {question}
"""


class AnswerWithSources(BaseModel):
    """An answer to the question, with sources and reasoning."""
    answer: str = Field(description="Answer to question")
    sources: str = Field(description="Full direct text chunk from the context used to answer the question")
    reasoning: str = Field(description="Explain the reasoning of the answer based on the sources")


class ExtractedInfoWithSources(BaseModel):
    """Extracted information about the research article"""
    paper_title: AnswerWithSources
    paper_summary: AnswerWithSources
    publication_year: AnswerWithSources
    paper_authors: AnswerWithSources


# [UPGRADE v2] Prepend exact PDF page numbers so citations map directly to the PDF viewer
def format_docs(docs):
    return "\n\n".join(
        f"[Page {doc.metadata.get('page', 0) + 1}] {doc.page_content}"
        for doc in docs
    )


def query_document(vectorstore, query, api_key):
    """
    Query the Chroma vector store with Gemini and return a structured DataFrame.
    """

    """here we are replacing this with to backup API if one failed at that time

    llm = ChatGoogleGenerativeAI(
        model="gemini-3.1-flash-lite",
        google_api_key=api_key,
        timeout=20,
        max_retries=2
    )

    retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 3})
    prompt_template = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)

    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt_template
        | llm.with_structured_output(ExtractedInfoWithSources)
    )
    """
    model_names = [
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
        "gemini-4-hydrogen",
    ]

    llms = [
        ChatGoogleGenerativeAI(
            model=name,
            api_key=api_key,
            timeout=20,
            max_retries=1,
        ).with_structured_output(ExtractedInfoWithSources)
        for name in model_names
    ]

    structured_llm = llms[0].with_fallbacks(llms[1:])

    retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 3})
    prompt_template = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)

    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt_template
        | structured_llm
    )

    structured_response = rag_chain.invoke(query)
    data = (
        structured_response.model_dump()
        if isinstance(structured_response, BaseModel)
        else structured_response
    )
    df = pd.DataFrame([data])

    answer_row = []
    source_row = []
    reasoning_row = []

    for col in df.columns:
        answer_row.append(df[col][0]['answer'])
        source_row.append(df[col][0]['sources'])
        reasoning_row.append(df[col][0]['reasoning'])

    structured_response_df = pd.DataFrame(
        [answer_row, source_row, reasoning_row],
        columns=df.columns,
        index=['answer', 'source', 'reasoning']
    )

    return structured_response_df.T

# [UPGRADE v2] Free-form Q&A helper with page citations and 3-model fallback
def ask_custom_question(vectorstore, question, api_key):
    """
    Answer a custom free-form question about the uploaded PDF with page citations.
    """
    model_names = [
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
        "gemini-4-hydrogen",
    ]

    llms = [
        ChatGoogleGenerativeAI(
            model=name,
            api_key=api_key,
            timeout=20,
            max_retries=1,
        )
        for name in model_names
    ]

    llm = llms[0].with_fallbacks(llms[1:])
    retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 4})

    qa_prompt = ChatPromptTemplate.from_template(
        """You are a precise research assistant. Answer the question using ONLY the provided context.
Cite the page numbers (e.g., [Page 2]) in your answer. If the answer is not in the context, state that clearly.

Context:
{context}

Question: {question}

Answer:"""
    )

    qa_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | qa_prompt
        | llm
    )

    response = qa_chain.invoke(question)

    if isinstance(response.content, list):
        return "".join(
            block.get("text", "")
            for block in response.content
            if isinstance(block, dict) and block.get("type") == "text"
        )

    return str(response.content)