
# 🚀 RepoMind – AI-Powered GitHub Code Assistant

RepoMind is an AI-powered GitHub code assistant that helps developers understand, analyze, and explore GitHub repositories using **Retrieval-Augmented Generation (RAG)**.

It combines semantic search, vector embeddings, and Large Language Models (LLMs) to provide context-aware answers based on the actual source code and documentation of a repository.

Instead of manually navigating through multiple files, developers can interact with their repositories using natural language.

---

## 📌 Problem Statement

Understanding an unfamiliar GitHub repository can be challenging, especially when it contains multiple files, complex code structures, and extensive documentation.

Developers often spend significant time:
- Understanding the overall project architecture.
- Identifying the purpose of individual files.
- Searching for relevant functions and code snippets.
- Understanding how different components interact.
- Finding answers to specific questions about the codebase.

RepoMind addresses these challenges by providing an intelligent assistant that retrieves relevant repository content and generates meaningful explanations using AI.

---

## 🎯 Project Objectives

- Simplify the process of understanding GitHub repositories.
- Automate repository summarization.
- Provide file-level code explanations.
- Enable natural-language interaction with source code.
- Implement semantic search using vector embeddings.
- Use Retrieval-Augmented Generation for context-aware responses.
- Maintain a persistent local vector database.

---

## ✨ Features

### 1. Quick Project Summary
Generate a concise overview of a GitHub repository, including its purpose and important components.

### 2. Explain Specific File
Select a file and receive an AI-generated explanation of its functionality.

### 3. Ask Custom Questions
Ask natural-language questions about the repository and receive answers based on relevant source code and documentation.

### 4. Semantic Search
Retrieve relevant code and documentation using vector similarity.

### 5. Persistent Vector Database
Store repository embeddings locally using ChromaDB.

### 6. Interactive User Interface
Use a simple and intuitive Streamlit interface to interact with GitHub repositories.

---

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core application |
| Streamlit | Web interface |
| GitPython | Repository cloning |
| SentenceTransformers | Semantic embeddings |
| all-MiniLM-L6-v2 | Embedding model |
| ChromaDB | Vector database |
| Google Gemini API | AI response generation |
| Google GenAI SDK | Gemini integration |

---

## 🧠 System Architecture

RepoMind follows a Retrieval-Augmented Generation architecture.

The major components are:

1. **Repository Loader** – Clones the repository and collects supported files.
2. **Text Processing** – Reads and processes repository content.
3. **Text Chunking** – Splits large files into smaller, overlapping chunks.
4. **Embedding Generation** – Converts text into vector representations.
5. **Vector Storage** – Stores embeddings and text in ChromaDB.
6. **Semantic Retrieval** – Finds relevant chunks based on the user's query.
7. **LLM Response Generation** – Sends retrieved context to Gemini.
8. **Streamlit Interface** – Displays summaries, explanations, and answers.

---

## 🔄 How RepoMind Works

```text
User
 |
 | Enter GitHub Repository URL
 v
GitHub Repository
 |
 | Clone using GitPython
 v
Repository Loader
 |
 | Extract Supported Files
 v
Text Processing
 |
 | Split into Overlapping Chunks
 v
SentenceTransformers
 |
 | Generate Embeddings
 v
ChromaDB Vector Database
 |
 | Store Embeddings and Text
 v
User Query
 |
 | Generate Query Embedding
 v
Semantic Search
 |
 | Retrieve Relevant Chunks
 v
Google Gemini API
 |
 | Generate Context-Aware Response
 v
Streamlit Interface
 |
 v
User
```

---

## 📂 Supported File Formats

RepoMind supports the following source code and documentation formats:

| File Extension | Description |
|---|---|
| `.py` | Python |
| `.ipynb` | Jupyter Notebook |
| `.html` | HTML |
| `.css` | CSS |
| `.js` | JavaScript |
| `.jsx` | React JavaScript |
| `.ts` | TypeScript |
| `.tsx` | React TypeScript |
| `.md` | Markdown |
| `.txt` | Text |
| `.json` | JSON |
| `.yml` | YAML |
| `.yaml` | YAML |

---

## 📐 Text Chunking and Embeddings

Large source files are divided into smaller text chunks to improve retrieval quality.

### Chunking Configuration

- **Chunk Size:** Approximately 1800 characters
- **Chunk Overlap:** Approximately 250 characters

Overlapping chunks help preserve context between adjacent sections of a file.

### Embedding Model

RepoMind uses the SentenceTransformers model:

`all-MiniLM-L6-v2`

The model converts text chunks into numerical vector representations.

These embeddings are stored in ChromaDB and used for similarity-based retrieval.

---

## 🗄️ Vector Database

RepoMind uses **ChromaDB** as its vector database.

The database stores:

- Text chunks extracted from the repository.
- Embeddings generated by SentenceTransformers.
- Metadata associated with source files.

ChromaDB enables semantic retrieval by comparing the user's query with stored embeddings.

The vector database is maintained locally by the application.

---

## 🤖 Retrieval-Augmented Generation (RAG)

RepoMind uses Retrieval-Augmented Generation to improve the relevance of AI-generated responses.

The RAG pipeline consists of:

1. Receiving a user query.
2. Converting the query into an embedding.
3. Searching the ChromaDB vector database.
4. Retrieving relevant repository chunks.
5. Providing the retrieved context to Gemini.
6. Generating a response grounded in the retrieved content.

This approach helps the language model answer questions using repository-specific information.

---

## 🔐 Privacy and Data Handling

RepoMind uses local repository processing and persistent local vector storage.

- Repository files are cloned and processed by the application.
- Embeddings are stored in a local ChromaDB database.
- Gemini is used for AI response generation.
- Retrieved repository content is sent to the configured Gemini API.

**Important:** RepoMind is not entirely offline because Gemini response generation uses a cloud API. Avoid processing confidential repositories or sensitive credentials unless you are authorized to send their content to the configured service.

---

## 🚀 Installation and Setup

### Prerequisites

- Python 3.10 or compatible version
- Git
- pip
- Google Gemini API key

### Step 1: Clone the Repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd RepoMind
```

### Step 2: Create a Virtual Environment

```bash
python -m venv venv
```

### Step 3: Activate the Virtual Environment

**Windows**

```bash
venv\Scripts\activate
```

**Linux / macOS**

```bash
source venv/bin/activate
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

Alternatively, install the main dependencies:

```bash
pip install streamlit GitPython sentence-transformers chromadb google-genai
```

### Step 5: Configure the Gemini API Key

Create a `.env` file in the root directory.

Add your API key:

```env
GEMINI_API_KEY=your_api_key_here
```

Ensure that the application loads this environment variable correctly.

Never upload your API key to GitHub.

### Step 6: Run the Application

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal to access RepoMind.

---

## 📖 Usage Instructions

1. Launch the RepoMind application.
2. Enter the URL of a GitHub repository.
3. Allow the application to clone and process the repository.
4. Wait for the repository embeddings to be generated and stored.
5. Select the required feature:
   - Quick Project Summary
   - Explain Specific File
   - Ask Custom Question
6. Enter your question or select a file.
7. View the AI-generated response.

---

## 📁 Project Structure

```text
RepoMind/
├── app.py
├── requirements.txt
├── README.md
├── .env
└── chroma_db/
```

---

## 🧪 Testing

RepoMind can be evaluated using the following test cases:

| Test Case | Expected Result |
|---|---|
| Valid GitHub repository URL | Repository is cloned successfully |
| Invalid repository URL | Appropriate error message is displayed |
| Repository with supported files | Files are extracted and indexed |
| Quick Project Summary | Summary is generated using repository context |
| Explain Specific File | Selected file is explained |
| Ask Custom Question | Relevant repository information is retrieved |
| Vector database persistence | Previously indexed data remains available |
| Gemini API failure | Application handles the error appropriately |

Actual test results should be recorded after executing the corresponding test cases.

---

## ⚠️ Limitations

- Repository processing time depends on repository size.
- Only supported file formats are processed.
- Retrieval quality depends on chunking, embeddings, and the relevance of indexed content.
- Gemini response generation requires an internet connection and a valid API key.
- AI-generated responses may occasionally contain inaccuracies.
- Very large repositories may require additional optimization.

---

## 🔮 Future Enhancements

- Support for additional programming languages.
- Improved code chunking and retrieval strategies.
- File and line-level references in AI responses.
- Repository architecture visualization.
- Dependency analysis.
- Code quality and bug detection.
- Support for multiple embedding models.
- Advanced filtering and ranking of retrieved chunks.
- Improved handling of large repositories.
