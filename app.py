from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path

import streamlit as st
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


PROJECT_DIR = Path(__file__).resolve().parent
STORE_DIR = PROJECT_DIR / "store"
COLLECTION_NAME = "rag777_ollama"


st.set_page_config(page_title="RAG-777 | Assistant PDF", page_icon="📚", layout="wide")


@st.cache_resource(show_spinner=False)
def get_embeddings(model_name: str, base_url: str) -> OllamaEmbeddings:
    return OllamaEmbeddings(model=model_name, base_url=base_url)


@st.cache_resource(show_spinner=False)
def get_vector_store(embedding_model: str, base_url: str) -> Chroma:
    return Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=str(STORE_DIR),
        embedding_function=get_embeddings(embedding_model, base_url),
    )


def index_pdfs(files, vector_store: Chroma, chunk_size: int, chunk_overlap: int) -> int:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
    )
    all_chunks = []
    for uploaded_file in files:
        file_bytes = uploaded_file.getvalue()
        digest = hashlib.sha256(file_bytes).hexdigest()
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as temp_file:
            temp_file.write(file_bytes)
            temp_path = Path(temp_file.name)
        try:
            pages = PyPDFLoader(str(temp_path)).load()
        finally:
            temp_path.unlink(missing_ok=True)

        chunks = splitter.split_documents(pages)
        for chunk in chunks:
            page_number = int(chunk.metadata.get("page", 0)) + 1
            chunk.metadata.update(
                {
                    "source": uploaded_file.name,
                    "page": page_number,
                    "file_hash": digest,
                }
            )
        all_chunks.extend(chunks)

    if all_chunks:
        ids = [
            hashlib.sha256(
                f"{doc.metadata['file_hash']}:{doc.metadata['page']}:{doc.metadata.get('start_index', i)}".encode()
            ).hexdigest()
            for i, doc in enumerate(all_chunks)
        ]
        vector_store.add_documents(all_chunks, ids=ids)
    return len(all_chunks)


def answer_question(question: str, vector_store: Chroma, chat_model: str, base_url: str, k: int):
    matches = vector_store.similarity_search(question, k=k)
    if not matches:
        return "Aucun document indexé. Ajoutez d’abord un PDF dans la barre latérale.", []

    context = "\n\n---\n\n".join(
        f"[Source : {doc.metadata.get('source', 'PDF')}, page {doc.metadata.get('page', '?')}]\n{doc.page_content}"
        for doc in matches
    )
    llm = ChatOllama(model=chat_model, base_url=base_url, temperature=0)
    prompt = f"""Réponds à la question en français en t'appuyant uniquement sur le contexte fourni.
Si le contexte ne contient pas la réponse, dis clairement que tu ne la trouves pas dans les documents.
Cite les sources en mentionnant le nom du fichier et le numéro de page.

CONTEXTE :
{context}

QUESTION :
{question}
"""
    return llm.invoke(prompt).content, matches


st.title("📚 Assistant de documents RAG-777")
st.caption("Posez des questions sur vos PDF avec des modèles Ollama exécutés localement.")

with st.sidebar:
    st.header("Configuration Ollama")
    base_url = st.text_input("Adresse Ollama", value=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))
    embedding_name = st.text_input("Modèle d’embeddings", value="nomic-embed-text")
    chat_name = st.text_input("Modèle de réponse", value="llama3.2")
    k = st.slider("Passages à rechercher", min_value=1, max_value=10, value=4)
    st.divider()
    st.subheader("Ajouter des PDF")
    uploaded_files = st.file_uploader(
        "Choisissez un ou plusieurs fichiers PDF",
        type=["pdf"],
        accept_multiple_files=True,
    )
    chunk_size = st.number_input("Taille des passages", min_value=200, max_value=3000, value=1000, step=100)
    chunk_overlap = st.number_input("Chevauchement", min_value=0, max_value=500, value=150, step=25)
    index_button = st.button("Indexer les PDF", type="primary", disabled=not uploaded_files, use_container_width=True)
    st.caption(f"Base locale : `{STORE_DIR}` · Collection : `{COLLECTION_NAME}`")

try:
    vector_store = get_vector_store(embedding_name, base_url)
except Exception as exc:
    st.error(f"Impossible de préparer Chroma : {exc}")
    st.stop()

if index_button and uploaded_files:
    try:
        with st.spinner("Lecture et indexation des PDF avec Ollama…"):
            count = index_pdfs(uploaded_files, vector_store, int(chunk_size), int(chunk_overlap))
        st.success(f"Indexation terminée : {count} passages ajoutés.")
    except Exception as exc:
        st.error(f"Échec de l’indexation : {exc}")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("Passages utilisés"):
                for doc in message["sources"]:
                    st.markdown(f"**{doc.metadata.get('source', 'PDF')} — page {doc.metadata.get('page', '?')}**")
                    st.write(doc.page_content)

question = st.chat_input("Posez une question sur vos documents…")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Recherche dans les documents et génération de la réponse…"):
                answer, sources = answer_question(question, vector_store, chat_name, base_url, k)
            st.markdown(answer)
            if sources:
                with st.expander("Passages utilisés"):
                    for doc in sources:
                        st.markdown(f"**{doc.metadata.get('source', 'PDF')} — page {doc.metadata.get('page', '?')}**")
                        st.write(doc.page_content)
            st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})
        except Exception as exc:
            st.error(f"Ollama n’a pas pu répondre : {exc}. Vérifiez qu’Ollama est lancé et que les modèles sont téléchargés.")
