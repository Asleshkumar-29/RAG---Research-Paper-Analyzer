import os
import base64
import streamlit as st
from dotenv import load_dotenv
from functions import *

load_dotenv(override=True)
API_KEY = os.environ.get("GEMINIAI_API_KEY", "")

# [UPGRADE v2] Initialize session state keys for metrics, extracted table, and Q&A history
for key in ["vector_store", "processed_file", "extracted_df", "page_count", "chat_history"]:
    if key not in st.session_state:
        st.session_state[key] = [] if key == "chat_history" else None


def display_pdf(uploaded_file):
    bytes_data = uploaded_file.getvalue()
    base64_pdf = base64.b64encode(bytes_data).decode("utf-8")
    pdf_display = f'<iframe src="data:application/pdf;base64,{base64_pdf}" width="100%" height="750" type="application/pdf"></iframe>'
    st.markdown(pdf_display, unsafe_allow_html=True)


st.set_page_config(layout="wide", page_title="RAG Research Paper Extractor")
st.title("RAG Research Paper Extractor")

st.markdown(
    """
    <style>
    [data-testid="stMetricValue"] {
        font-size: 1.4rem !important;
        white-space: normal !important;
        overflow-wrap: break-word !important;
    }

    .watermark {
        position: fixed;
        bottom: 20px;
        right: 25px;
        font-size: 0.95rem;
        font-weight: 600;
        color: rgba(255, 255, 255, 0.25);
        z-index: 9999;
        pointer-events: none;
        user-select: none;
    }
    </style>
    <div class="watermark">Built by Pakki Aslesh Kumar | RAG Extractor</div>
    """,
    unsafe_allow_html=True,
)

col1, col2 = st.columns([0.45, 0.55], gap="large")

with col1:
    st.subheader("1. Upload Document")
    uploaded_file = st.file_uploader("Upload your PDF research paper:", type="pdf")

    if uploaded_file is not None:
        if not API_KEY:
            st.error("API key not configured on the server.")
        else:
            if st.session_state.processed_file != uploaded_file.name:
                with st.spinner("Indexing PDF into ChromaDB..."):
                    documents = get_pdf_text(uploaded_file)
                    st.session_state.page_count = len(documents)
                    st.session_state.vector_store = create_vectorstore_from_texts(
                        documents,
                        api_key=API_KEY,
                        file_name=uploaded_file.name,
                    )
                    st.session_state.processed_file = uploaded_file.name
                    st.session_state.extracted_df = None
                    st.session_state.chat_history = []

            st.success("Document Indexed & Ready")

            # [UPGRADE v2] Document indexing metrics
            m1, m2 = st.columns([0.35,0.65])
            m1.metric("Total Pages", st.session_state.page_count or "Ready")
            m2.metric("Document Status", "Successfully Uploaded")

            st.divider()
            st.subheader("2. Structured Metadata Extraction")
            if st.button("Generate Metadata Table", type="primary", use_container_width=True):
                with st.spinner("Extracting paper metadata with Gemini..."):
                    st.session_state.extracted_df = query_document(
                        vectorstore=st.session_state.vector_store,
                        query="Give me the title, summary, publication date, and authors of the research paper.",
                        api_key=API_KEY,
                    )

            # [UPGRADE v2] Free-form "Ask the Paper" Q&A interface
            st.divider()
            st.subheader("3. Ask the Paper")
            user_question = st.text_input(
                "Ask a custom question about this paper:",
                placeholder="e.g., What datasets, architecture, or evaluation metrics were used?",
            )
            if st.button("Ask Question", use_container_width=True) and user_question.strip():
                with st.spinner("Searching paper..."):
                    reply = ask_custom_question(
                        vectorstore=st.session_state.vector_store,
                        question=user_question,
                        api_key=API_KEY,
                    )
                    st.session_state.chat_history.append((user_question, reply))

            for q, a in reversed(st.session_state.chat_history):
                with st.expander(f"Q: {q}", expanded=True):
                    st.markdown(a)

with col2:
    if uploaded_file is not None:
        st.subheader("Document Preview")
        display_pdf(uploaded_file)

# [UPGRADE v2] Full-width wrapped table + CSV export below the two-column layout
if st.session_state.extracted_df is not None:
    st.divider()
    header_col, btn_col = st.columns([0.8, 0.2])
    with header_col:
        st.subheader("Extracted Research Paper Metadata")
    with btn_col:
        st.download_button(
            label="Download CSV",
            data=st.session_state.extracted_df.to_csv().encode("utf-8"),
            file_name=f"{os.path.splitext(st.session_state.processed_file)[0]}_extracted.csv",
            mime="text/csv",
            use_container_width=True,
        )
    st.table(st.session_state.extracted_df)