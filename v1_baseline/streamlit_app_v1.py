"""
import os
import base64
import streamlit as st
from dotenv import load_dotenv
from functions import *

# Load GEMINIAI_API_KEY from .env if available
load_dotenv(override=True)

# Initialize session state variables
if 'api_key' not in st.session_state:
    st.session_state.api_key = os.environ.get("GEMINIAI_API_KEY", "")
if 'vector_store' not in st.session_state:
    st.session_state.vector_store = None
if 'processed_file' not in st.session_state:
    st.session_state.processed_file = None


def display_pdf(uploaded_file):
    bytes_data = uploaded_file.getvalue()
    base64_pdf = base64.b64encode(bytes_data).decode('utf-8')
    pdf_display = f'<iframe src="data:application/pdf;base64,{base64_pdf}" width="100%" height="800" type="application/pdf"></iframe>'
    st.markdown(pdf_display, unsafe_allow_html=True)


def load_streamlit_page():
    st.set_page_config(layout="wide", page_title="Research Paper Extractor")

    col1, col2 = st.columns([0.5, 0.5], gap="large")

    with col1:
        st.header("Input your Gemini API key")
        st.text_input(
            'Gemini API key',
            type='password',
            key='api_key',
            label_visibility="collapsed"
        )
        st.header("Upload file")
        uploaded_file = st.file_uploader("Please upload your PDF document:", type="pdf")

    return col1, col2, uploaded_file


# Render page
col1, col2, uploaded_file = load_streamlit_page()

# Process the input PDF once per uploaded file
if uploaded_file is not None:
    with col2:
        display_pdf(uploaded_file)

    with col1:
        if not st.session_state.api_key:
            st.warning("Please enter your Gemini API key first.")
        else:
            if st.session_state.processed_file != uploaded_file.name:
                with st.spinner("Processing PDF and creating vector store..."):
                    documents = get_pdf_text(uploaded_file)
                    st.session_state.vector_store = create_vectorstore_from_texts(
                        documents,
                        api_key=st.session_state.api_key,
                        file_name=uploaded_file.name
                    )
                    st.session_state.processed_file = uploaded_file.name
            st.success("Input Processed")

# Generate answer table
with col1:
    if st.button("Generate table"):
        if not st.session_state.api_key:
            st.error("Please enter your Gemini API key.")
        elif st.session_state.vector_store is None:
            st.error("Please upload a PDF document first.")
        else:
            with st.spinner("Generating answer..."):
                answer = query_document(
                    vectorstore=st.session_state.vector_store,
                    query="Give me the title, summary, publication date, and authors of the research paper.",
                    api_key=st.session_state.api_key
                )
                st.write(answer)

"""

import os
import base64
import streamlit as st
from dotenv import load_dotenv
from functions_v1 import *

# Load GEMINIAI_API_KEY strictly on the Python backend
load_dotenv(override=True)
API_KEY = os.environ.get("GEMINIAI_API_KEY", "")

if 'vector_store' not in st.session_state:
    st.session_state.vector_store = None
if 'processed_file' not in st.session_state:
    st.session_state.processed_file = None


def display_pdf(uploaded_file):
    bytes_data = uploaded_file.getvalue()
    base64_pdf = base64.b64encode(bytes_data).decode('utf-8')
    pdf_display = f'<iframe src="data:application/pdf;base64,{base64_pdf}" width="100%" height="800" type="application/pdf"></iframe>'
    st.markdown(pdf_display, unsafe_allow_html=True)


def load_streamlit_page():
    st.set_page_config(layout="wide", page_title="Research Papers Extractor")
    col1, col2 = st.columns([0.5, 0.5], gap="large")

    with col1:
        st.header("Upload file")
        uploaded_file = st.file_uploader("Please upload your PDF document:", type="pdf")

    return col1, col2, uploaded_file


col1, col2, uploaded_file = load_streamlit_page()

if uploaded_file is not None:
    with col2:
        display_pdf(uploaded_file)

    with col1:
        if not API_KEY:
            st.error("API key not configured on the server.")
        else:
            if st.session_state.processed_file != uploaded_file.name:
                with st.spinner("Processing PDF and creating vector store..."):
                    documents = get_pdf_text(uploaded_file)
                    st.session_state.vector_store = create_vectorstore_from_texts(
                        documents,
                        api_key=API_KEY,
                        file_name=uploaded_file.name
                    )
                    st.session_state.processed_file = uploaded_file.name
            st.success("Input Processed")

with col1:
    if st.button("Generate table"):
        if not API_KEY:
            st.error("API key not configured on the server.")
        elif st.session_state.vector_store is None:
            st.error("Please upload a PDF document first.")
        else:
            with st.spinner("Generating answer..."):
                answer = query_document(
                    vectorstore=st.session_state.vector_store,
                    query="Give me the title, summary, publication date, and authors of the research paper.",
                    api_key=API_KEY
                )
                st.write(answer)