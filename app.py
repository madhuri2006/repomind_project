import os
import json
import shutil
import tempfile
from pathlib import Path

import streamlit as st
import chromadb
from git import Repo
from sentence_transformers import SentenceTransformer
from google import genai
from dotenv import load_dotenv

# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------
load_dotenv()

st.set_page_config(
    page_title="RepoMind - GitHub Code Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
CHROMA_DIR = Path(__file__).parent / "chroma_db"
COLLECTION_NAME = "code_collection"

# ---------------------------------------------------------
# Styling
# ---------------------------------------------------------
st.markdown("""
<style>
    .stApp, .main { background: #0a0e1a; }
    .dark-card {
        background: #1a1f2e; border-radius: 15px; padding: 25px;
        margin-bottom: 20px; border: 1px solid #2a3040;
        box-shadow: 0 4px 6px rgba(0,0,0,0.3);
    }
    .success-msg {
        background: #0a2e1a; border-left: 4px solid #00ff88;
        padding: 15px; border-radius: 10px; margin: 15px 0; color: #00ff88;
    }
    .answer-dark {
        background: #1a1f2e; border-left: 4px solid #00ff88;
        padding: 20px; border-radius: 10px; margin: 20px 0; color: #e0e0e0;
    }
    .stButton > button {
        background: linear-gradient(135deg, #00ff88 0%, #00b366 100%);
        color: #0a0e1a; border: none; padding: 12px 28px;
        border-radius: 30px; font-weight: 600;
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 5px 15px rgba(0,255,136,0.3);
    }
    .stMarkdown, .stText, .stCaption { color: #e0e0e0; }
    h1, h2, h3, h4 { color: #00ff88 !important; }
    .stRadio > div, .stSelectbox > div { background: #1a1f2e; }
    .stCodeBlock { background: #0d1117 !important; }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# Session state
# ---------------------------------------------------------
DEFAULT_STATE = {
    "collection": None,
    "repo_loaded": False,
    "file_list": [],
    "repo_name": "",
    "code_files": [],
    "upload_success": False,
    "embedding_model": None,
    "chroma_client": None,
    "gemini_client": None,
}
for key, value in DEFAULT_STATE.items():
    if key not in st.session_state:
        st.session_state[key] = value

# ---------------------------------------------------------
# Models and API
# ---------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_embedding_model():
    """Load the local embedding model once and reuse it."""
    return SentenceTransformer(EMBEDDING_MODEL_NAME)


def get_gemini_client():
    """Create a Gemini API client using the key in .env or Streamlit secrets."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        try:
            api_key = st.secrets.get("GEMINI_API_KEY")
        except Exception:
            api_key = None

    if not api_key:
        raise ValueError(
            "Gemini API key not found. Add GEMINI_API_KEY to your .env file."
        )
    return genai.Client(api_key=api_key)


import time
import random

def generate_with_gemini(prompt, client):
    """Generate text with retry/backoff for temporary Gemini service errors."""
    max_attempts = 4

    for attempt in range(max_attempts):
        try:
            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt,
            )
            answer = getattr(response, "text", None)
            return answer.strip() if answer else "Gemini returned an empty response."

        except Exception as exc:
            error_text = str(exc)
            is_temporary = any(
                marker in error_text.upper()
                for marker in ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED",
                               "500", "INTERNAL")
            )

            if is_temporary and attempt < max_attempts - 1:
                # 2, 4, 8 seconds (plus small jitter)
                wait_seconds = (2 ** (attempt + 1)) + random.uniform(0, 0.5)
                time.sleep(wait_seconds)
                continue

            if "503" in error_text or "UNAVAILABLE" in error_text.upper():
                return (
                    "Gemini is temporarily overloaded (503 UNAVAILABLE). "
                    "Please try again in a few minutes. If this keeps happening, "
                    "change GEMINI_MODEL in your .env file to another model "
                    "available to your API key."
                )

            if "429" in error_text or "RESOURCE_EXHAUSTED" in error_text.upper():
                return (
                    "Gemini API quota or rate limit reached (429). "
                    "Wait before trying again, or check your API quota and billing."
                )

            return f"Gemini API error: {error_text}"


# ---------------------------------------------------------
# Repository ingestion
# ---------------------------------------------------------
def read_ipynb_content(file_path):
    """Extract code and markdown cells from a Jupyter notebook."""
    try:
        with open(file_path, "r", encoding="utf-8") as file:
            notebook = json.load(file)

        sections = []
        for cell in notebook.get("cells", []):
            cell_type = cell.get("cell_type", "")
            source = cell.get("source", [])
            cell_text = "".join(source) if isinstance(source, list) else str(source)

            if cell_type in ("code", "markdown") and cell_text.strip():
                sections.append(f"[{cell_type.upper()}]\n{cell_text}")
        return "\n\n".join(sections)
    except Exception:
        return ""


def clone_repo_temp(repo_url):
    """Clone a public or accessible GitHub repository into a temporary folder."""
    temp_dir = tempfile.mkdtemp(prefix="repomind_")
    repo_path = os.path.join(temp_dir, "repo")
    try:
        Repo.clone_from(repo_url, repo_path, depth=1)
        return repo_path, temp_dir
    except Exception:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise


def load_code_files(repo_path):
    """Read supported source and documentation files from the repository."""
    code_files = []
    file_details = []

    supported_extensions = {
        ".py": "python",
        ".ipynb": "notebook",
        ".html": "html",
        ".css": "css",
        ".js": "javascript",
        ".jsx": "javascript",
        ".ts": "typescript",
        ".tsx": "typescript",
        ".md": "text",
        ".txt": "text",
        ".json": "text",
        ".yml": "text",
        ".yaml": "text",
    }
    skip_folders = {
        ".git", "__pycache__", "node_modules", "venv", ".venv",
        "env", "dist", "build", ".next", "chroma_db",
    }

    for root, dirs, files in os.walk(repo_path):
        dirs[:] = [directory for directory in dirs if directory not in skip_folders]

        for filename in files:
            extension = Path(filename).suffix.lower()
            if extension not in supported_extensions:
                continue

            full_path = os.path.join(root, filename)
            relative_path = os.path.relpath(full_path, repo_path)

            try:
                if extension == ".ipynb":
                    content = read_ipynb_content(full_path)
                else:
                    with open(full_path, "r", encoding="utf-8", errors="ignore") as file:
                        content = file.read()

                # Avoid sending extremely large individual files to the model.
                content = content[:30000]
                if not content.strip():
                    continue

                file_type = supported_extensions[extension]
                code_files.append({
                    "path": relative_path,
                    "content": content,
                    "type": file_type,
                    "ext": extension,
                })
                file_details.append(f"{relative_path} ({file_type.title()})")
            except (OSError, UnicodeError):
                continue

    return code_files, file_details


# ---------------------------------------------------------
# RAG: chunking, embeddings, vector search
# ---------------------------------------------------------
def chunk_text(content, file_path, chunk_size=1800, overlap=250):
    """
    Split source text into overlapping character chunks.
    This keeps code indentation and line breaks, unlike whitespace splitting.
    """
    content = content.strip()
    if not content:
        return []

    chunks = []
    start = 0
    while start < len(content):
        end = min(start + chunk_size, len(content))

        # Prefer ending at a newline to avoid cutting a code line in half.
        if end < len(content):
            newline_position = content.rfind("\n", start, end)
            if newline_position > start + chunk_size // 2:
                end = newline_position

        piece = content[start:end].strip()
        if piece:
            chunks.append({
                "text": piece,
                "metadata": {"source": file_path},
            })

        if end >= len(content):
            break
        start = max(end - overlap, start + 1)

    return chunks


def get_chroma_client():
    if st.session_state.chroma_client is None:
        CHROMA_DIR.mkdir(parents=True, exist_ok=True)
        st.session_state.chroma_client = chromadb.PersistentClient(
            path=str(CHROMA_DIR)
        )
    return st.session_state.chroma_client


def create_vector_store(code_files):
    """Create a ChromaDB collection with local SentenceTransformer embeddings."""
    client = get_chroma_client()

    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    embedding_model = load_embedding_model()
    all_chunks, all_metadatas, all_ids = [], [], []

    for file_info in code_files:
        chunks = chunk_text(file_info["content"], file_info["path"])
        safe_path = file_info["path"].replace("/", "_").replace("\\", "_")
        for index, chunk in enumerate(chunks):
            all_chunks.append(chunk["text"])
            all_metadatas.append(chunk["metadata"])
            all_ids.append(f"{safe_path}_{index}")

    if not all_chunks:
        raise ValueError("No readable code or documentation chunks were found.")

    batch_size = 64
    for start in range(0, len(all_chunks), batch_size):
        batch_chunks = all_chunks[start:start + batch_size]
        embeddings = embedding_model.encode(
            batch_chunks,
            show_progress_bar=False,
        ).tolist()

        collection.add(
            ids=all_ids[start:start + batch_size],
            documents=batch_chunks,
            metadatas=all_metadatas[start:start + batch_size],
            embeddings=embeddings,
        )

    return collection


def get_relevant_context(collection, question, k=5):
    """Retrieve the most relevant code chunks for a question."""
    embedding_model = load_embedding_model()
    query_embedding = embedding_model.encode(
        [question],
        show_progress_bar=False,
    ).tolist()

    result_count = collection.count()
    if result_count == 0:
        return ""

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=min(k, result_count),
    )

    context_parts = []
    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]

    for document, metadata in zip(documents, metadatas):
        source = metadata.get("source", "Unknown file")
        context_parts.append(f"\n--- From {source} ---\n{document}")

    return "\n".join(context_parts)


# ---------------------------------------------------------
# Gemini-powered features
# ---------------------------------------------------------
def ask_gemini(question, context, client):
    prompt = f"""
You are RepoMind, a careful GitHub repository code analyst.

Answer the user's question using ONLY the repository context below.
- Explain the relevant files and functions clearly.
- If the context does not contain enough information, say what is missing.
- Do not invent functions, filenames, APIs, or implementation details.
- Include filenames when referring to code.

REPOSITORY CONTEXT:
{context}

USER QUESTION:
{question}

Give a concise, useful answer:
"""
    return generate_with_gemini(prompt, client)


def get_file_summary(file_info, client):
    prompt = f"""
Explain the following repository file in clear, beginner-friendly language.
Cover its purpose, important functions/classes, inputs/outputs, and how it
appears to fit into the project. Do not claim behavior that is not visible
in the code.

File: {file_info['path']}
Type: {file_info['type']}

CODE:
{file_info['content'][:12000]}

Write a structured explanation:
"""
    return generate_with_gemini(prompt, client)


def get_project_summary(code_files, client):
    """Summarize actual file contents, not only filenames."""
    file_sections = []
    for file_info in code_files[:12]:
        file_sections.append(
            f"\nFILE: {file_info['path']}\n"
            f"TYPE: {file_info['type']}\n"
            f"CONTENT:\n{file_info['content'][:2500]}"
        )

    project_context = "\n".join(file_sections)
    prompt = f"""
You are analyzing a GitHub repository for RepoMind.

Based ONLY on the repository files below, write a concise project overview
(maximum 180 words). Cover:
1. What the project does.
2. Main technologies/frameworks that are evidenced by the files.
3. Main features or components.
4. Important entry-point files, if identifiable.

Do not infer features from filenames alone. If something cannot be determined,
say so. The repository may contain more files than the sample shown.

Total indexed files: {len(code_files)}

REPOSITORY FILES:
{project_context}

PROJECT SUMMARY:
"""
    return generate_with_gemini(prompt, client)


# ---------------------------------------------------------
# Sidebar
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("## 📚 RepoMind")
    st.caption("AI-powered GitHub Code Assistant")
    st.markdown("---")

    api_key_present = bool(os.getenv("GEMINI_API_KEY"))
    if not api_key_present:
        try:
            api_key_present = bool(st.secrets.get("GEMINI_API_KEY"))
        except Exception:
            pass

    if not api_key_present:
        st.warning("Add your Gemini API key to the .env file to enable AI features.")

    repo_url = st.text_input(
        "🔗 GitHub Repository URL",
        placeholder="https://github.com/username/repository",
    )

    if st.button("📥 Load Repository", use_container_width=True):
        if not repo_url.strip():
            st.warning("Please enter a GitHub repository URL.")
        elif not (
            repo_url.strip().startswith("https://github.com/")
            or repo_url.strip().startswith("https://")
        ):
            st.warning("Please enter a valid HTTPS repository URL.")
        else:
            temp_dir = None
            try:
                with st.spinner("Connecting to Gemini..."):
                    gemini_client = get_gemini_client()
                    st.session_state.gemini_client = gemini_client

                repo_name = repo_url.rstrip("/").split("/")[-1].replace(".git", "")
                with st.spinner(f"Cloning {repo_name}..."):
                    repo_path, temp_dir = clone_repo_temp(repo_url.strip())

                with st.spinner("Reading repository files..."):
                    code_files, file_details = load_code_files(repo_path)

                if not code_files:
                    raise ValueError("No supported source or documentation files were found.")

                with st.spinner("Building local semantic search index..."):
                    collection = create_vector_store(code_files)

                st.session_state.repo_name = repo_name
                st.session_state.code_files = code_files
                st.session_state.file_list = file_details
                st.session_state.collection = collection
                st.session_state.repo_loaded = True
                st.session_state.upload_success = True

                st.success("Repository loaded successfully!")

            except Exception as exc:
                st.error(f"Could not load repository: {str(exc)}")
            finally:
                if temp_dir and os.path.exists(temp_dir):
                    shutil.rmtree(temp_dir, ignore_errors=True)

    if st.session_state.upload_success:
        st.markdown("---")
        st.markdown("### ✅ Repository Loaded")
        st.markdown(f"**Name:** `{st.session_state.repo_name}`")
        st.markdown(f"**Indexed files:** {len(st.session_state.file_list)}")

        counts = {}
        for file_info in st.session_state.code_files:
            label = file_info["type"].title()
            counts[label] = counts.get(label, 0) + 1

        st.markdown("**Files Found:**")
        for label, count in sorted(counts.items()):
            st.markdown(f"- {label}: {count}")


# ---------------------------------------------------------
# Main page
# ---------------------------------------------------------
if not st.session_state.repo_loaded:
    st.markdown('<div class="dark-card">', unsafe_allow_html=True)
    st.markdown("## 🌙 RepoMind")
    st.markdown("### Your AI-powered GitHub Code Assistant")
    st.markdown("Load a GitHub repository and explore its code using natural language.")
    st.markdown("""
    **Get started in 3 steps:**
    1. Add your Gemini API key to `.env`.
    2. Enter a GitHub repository URL in the sidebar and load it.
    3. Choose a feature: project summary, file explanation, or custom question.
    """)
    st.markdown("</div>", unsafe_allow_html=True)

    st.info(
        "The app runs on your computer. Gemini handles text generation through "
        "the API, while embeddings and vector search run locally."
    )

else:
    st.markdown(
        f"""
        <div class="success-msg">
            ✅ <strong>Repository loaded successfully!</strong><br>
            📁 {st.session_state.repo_name} —
            {len(st.session_state.file_list)} files indexed
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="dark-card">', unsafe_allow_html=True)
    st.markdown("## 🤔 What would you like to do?")
    option = st.radio(
        "Choose a feature",
        [
            "📋 Quick Project Summary",
            "📖 Explain Specific File",
            "💬 Ask Custom Question",
        ],
        horizontal=True,
        label_visibility="collapsed",
    )
    st.markdown("</div>", unsafe_allow_html=True)

    # Reuse the client created while loading the repository.
    try:
        gemini_client = st.session_state.gemini_client or get_gemini_client()
        st.session_state.gemini_client = gemini_client
    except Exception as exc:
        gemini_client = None
        st.error(str(exc))

    if option == "📋 Quick Project Summary":
        st.markdown('<div class="dark-card">', unsafe_allow_html=True)
        st.markdown("## 📋 Project Summary")

        if st.button("🔍 Generate Summary", use_container_width=True, disabled=gemini_client is None):
            with st.spinner("Gemini is analyzing the repository..."):
                summary = get_project_summary(
                    st.session_state.code_files,
                    gemini_client,
                )
            st.markdown('<div class="answer-dark">', unsafe_allow_html=True)
            st.markdown("### ✨ Project Overview")
            st.markdown(summary)
            st.markdown("</div>", unsafe_allow_html=True)

            with st.expander("📁 View File Structure"):
                for filename in st.session_state.file_list[:100]:
                    st.markdown(f"- `{filename}`")

        st.markdown("</div>", unsafe_allow_html=True)

    elif option == "📖 Explain Specific File":
        st.markdown('<div class="dark-card">', unsafe_allow_html=True)
        st.markdown("## 📖 Explain a Specific File")

        file_options = [
            f"{file_info['path']} [{file_info['type'].upper()}]"
            for file_info in st.session_state.code_files
        ]
        selected_file = st.selectbox("Choose a file:", file_options)

        if selected_file:
            selected_path = selected_file.rsplit(" [", 1)[0]
            file_info = next(
                (
                    item for item in st.session_state.code_files
                    if item["path"] == selected_path
                ),
                None,
            )

            if file_info:
                st.markdown(f"**File:** `{file_info['path']}`")
                st.markdown(f"**Type:** {file_info['type'].upper()}")

                if st.button(
                    "🔍 Explain This File",
                    use_container_width=True,
                    disabled=gemini_client is None,
                ):
                    with st.spinner("Gemini is analyzing the file..."):
                        explanation = get_file_summary(file_info, gemini_client)

                    st.markdown('<div class="answer-dark">', unsafe_allow_html=True)
                    st.markdown("### 📄 File Explanation")
                    st.markdown(explanation)
                    st.markdown("</div>", unsafe_allow_html=True)

                    with st.expander("📝 View Source Code"):
                        st.code(file_info["content"][:12000])

        st.markdown("</div>", unsafe_allow_html=True)

    else:
        st.markdown('<div class="dark-card">', unsafe_allow_html=True)
        st.markdown("## 💬 Ask Anything About Your Repository")

        question = st.text_area(
            "Your question:",
            placeholder=(
                "Example: How does authentication work? "
                "What is the purpose of main.py? "
                "How do the frontend and backend interact?"
            ),
            height=120,
        )

        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            ask_button = st.button(
                "🔍 Get Answer",
                use_container_width=True,
                disabled=gemini_client is None,
            )

        if ask_button and question.strip():
            with st.spinner("Searching the repository..."):
                context = get_relevant_context(
                    st.session_state.collection,
                    question.strip(),
                    k=5,
                )

            if not context:
                st.warning("No relevant code context was found for this question.")
            else:
                with st.spinner("Gemini is generating an answer..."):
                    answer = ask_gemini(question.strip(), context, gemini_client)

                st.markdown('<div class="answer-dark">', unsafe_allow_html=True)
                st.markdown("### ✨ Answer")
                st.markdown(answer)
                st.markdown("</div>", unsafe_allow_html=True)

                with st.expander("📂 Source Code Retrieved"):
                    st.code(context[:10000])

        elif ask_button and not question.strip():
            st.warning("Please enter a question.")

        st.markdown("</div>", unsafe_allow_html=True)

st.markdown("---")
st.markdown(
    "<p style='text-align:center;color:#888;'>"
    "⚡ Powered by Gemini API + local RAG | 🔒 Repository indexing stays local"
    "</p>",
    unsafe_allow_html=True,
)
