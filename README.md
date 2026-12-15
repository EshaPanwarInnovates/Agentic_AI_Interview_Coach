# 🤖 Agentic AI Interview Coach

An AI-powered mock interview platform that uses **LLMs, LangGraph, hybrid RAG, an orchestrator agent and question tools** to create a personalized and adaptive interview experience based on a candidate's **resume and job description**.

The system first analyzes the candidate's resume and the target job description, generates a personalized preparation roadmap, and then conducts an adaptive mock interview where the next question is selected based on the candidate's previous answers and interview history.

---

## 🚀 Features

* 📄 Upload a candidate **Resume (PDF)**
* 💼 Upload a **Job Description (PDF)**
* 🔎 Retrieve relevant information from the resume and job description using **hybrid RAG** (FAISS + BM25)
* 🔐 Separate search index for every interview session (users' documents never mix)
* 🧠 Generate a personalized interview preparation roadmap
* 🤖 Multi-agent architecture powered by **LangGraph**
* 🎯 Question tools for different interview categories (HR, technical, project, system design)
* 🎤 Conduct an adaptive mock interview
* 🔄 Dynamically select the next question based on the candidate's answer
* 💾 Store interview history using **SQLite**
* 🧠 Use previous interview turns to maintain context
* 📊 Final feedback report: overall score, strongest areas, recurring weaknesses and an improvement plan
* 📊 Evaluation script that measures retrieval accuracy and interview quality

---

## 🏗️ Architecture

```text
                    ┌─────────────────────┐
                    │      Streamlit      │
                    │      Frontend       │
                    └──────────┬──────────┘
                               │
                               │ HTTP
                               ▼
                    ┌─────────────────────┐
                    │       FastAPI       │
                    │       Backend       │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │ LangGraph           │
                    │ Orchestrator Agent  │
                    └──────────┬──────────┘
                               │
             ┌─────────────────┼─────────────────┐
             │                 │                 │
             ▼                 ▼                 ▼
      ┌────────────┐    ┌────────────┐    ┌────────────┐
      │ Resume / JD│    │ Preparation│    │  Memory    │
      │ Retrieval  │    │   Agent    │    │   Tool     │
      └─────┬──────┘    └────────────┘    └─────┬──────┘
            │                                    │
            ▼                                    ▼
      ┌────────────────────────────────────────────────┐
      │                Question Tools                 │
      │                                                │
      │ HR │ Technical │ Project │ System Design      │
      └──────────────────────┬─────────────────────────┘
                             │
                             ▼
                   ┌──────────────────────┐
                   │ Evaluator + Coach    │
                   │       Agent          │
                   └──────────┬───────────┘
                              │
                              ▼
                   ┌──────────────────────┐
                   │ Next Interview       │
                   │ Question             │
                   └──────────────────────┘

        ┌──────────────────────────────────┐
        │ SQLite Interview History         │
        └──────────────────────────────────┘
```

---

## 🧠 How the System Works

### 1. Resume and Job Description Upload

The user uploads:

* Resume PDF
* Job Description PDF

The FastAPI backend receives both files and passes them to the RAG pipeline.

---

### 2. Document Processing

The application extracts text from both PDFs using **PyMuPDF**.

The extracted text is:

1. Split into overlapping chunks of ~400 characters. The splitter cuts at paragraphs first, then lines, then sentences, so a resume bullet point usually stays in one chunk.
2. Cleaned
3. Indexed in **two ways**:
   * **FAISS** with `all-MiniLM-L6-v2` embeddings: search by **meaning**
   * **BM25**: search by **exact words** (good for skill names like "dbt" or "Kafka", which small embedding models can blur)

Each interview session gets its **own** indexes for:

* Resume
* Job Description

so two users never see each other's documents.

---

### 3. Retrieval-Augmented Generation

When information is required, the system retrieves the most relevant chunks from the resume or job description.

For example:

```text
Query:
"What technical skills does the candidate have?"

        ↓

FAISS (meaning)  +  BM25 (exact words)

        ↓

Merge the two rankings (Reciprocal Rank Fusion)

        ↓

Top relevant chunks

        ↓

LLM
```

This allows the system to ground candidate-specific responses in information actually present in the uploaded documents rather than relying only on the LLM's general knowledge.

---

## 🤖 Agent Architecture

The project uses a **LangGraph-based Orchestrator Agent** that calls tools.

* **Agents** make decisions with the LLM: the Orchestrator, the Preparation Agent and the Evaluator + Coach Agent.
* **Tools** do one fixed job when the orchestrator calls them: search, resume/JD/memory summaries, and the four question tools.

### Orchestrator Agent

The Orchestrator is the decision-making component.

It determines:

* Which tool should be called
* Which question tool should ask the next question
* When retrieval is required
* When the interview should continue
* When the interview should finish

The orchestrator uses LangGraph's tool-calling workflow.

---

### Resume Tool (`resume_tool`)

Responsible for extracting factual candidate information from the resume.

It is instructed not to invent:

* Skills
* Projects
* Experience
* Metrics
* Responsibilities

---

### Job Description Tool (`jd_tool`)

Analyzes the job description and extracts:

* Required skills
* Responsibilities
* Technical requirements
* Important job priorities

---

### Preparation Agent

Creates a personalized interview preparation roadmap using retrieved resume and job-description evidence.

The roadmap contains:

* **4 HR questions**
* **6 Technical questions**
* **5 Project questions**
* **5 Job-Specific / System Design questions**

Each question contains:

* Suggested answer
* Key points

The preparation stage uses a consolidated generation approach instead of making separate LLM calls for every category.

---

### HR Tool (`hr_tool`)

Generates behavioral and communication-oriented interview questions.

Example areas:

* Introduction
* Motivation
* Strengths
* Communication
* Behavioral situations

---

### Technical Tool (`technical_tool`)

Generates technical questions based on the candidate context and job requirements.

It focuses on areas such as:

* Programming
* Backend concepts
* Data engineering
* APIs
* Databases
* Other technologies relevant to the job description

---

### Project Tool (`project_tool`)

Generates project-oriented questions covering:

* Architecture
* Implementation
* Technical decisions
* Trade-offs
* Project-specific reasoning

---

### System Design Tool (`system_design_tool`)

Generates system-design and architecture questions involving areas such as:

* Scalability
* Architecture
* Distributed systems
* ETL
* Engineering trade-offs

---

### Evaluator + Coach Agent

During the mock interview, the candidate's answer is evaluated by a combined **Evaluator + Coach Agent**.

It produces structured information such as:

```json
{
  "score": 0,
  "relevance": 0,
  "technical_depth": 0,
  "completeness": 0,
  "clarity": 0,
  "strengths": [],
  "weaknesses": [],
  "improvement": "",
  "action": "follow_up|new_topic|finish",
  "focus": "",
  "reason": ""
}
```

The result is then used by the orchestrator to decide what should happen next.

---

# 🔄 Adaptive Interview Flow

The mock interview follows this workflow:

```text
Start Interview
       │
       ▼
Orchestrator
       │
       ▼
Select Question Tool
       │
       ▼
Generate Interview Question
       │
       ▼
Candidate Answers
       │
       ▼
Evaluator + Coach Agent
       │
       ├───────────────┐
       │               │
       ▼               ▼
Follow-up          New Topic
       │               │
       └───────┬───────┘
               ▼
      Question Tool
               │
               ▼
        Next Question
```

The next question is therefore not simply a fixed list. The system can select a follow-up question when the previous answer indicates an important weakness or an area that requires deeper exploration.

---

## 💾 Interview Memory

Interview turns are stored in **SQLite**.

The database stores:

* Session ID
* Turn number
* Question
* Candidate answer
* Evaluation
* Category
* Timestamp

This allows the application to retrieve previous turns from the same interview session.

The Memory Tool (`memory_tool`) can use this history to identify:

* Previously covered topics
* Questions already asked
* Strengths
* Weaknesses
* Potential gaps

---

## ⚡ LLM Optimization

The project is designed to reduce unnecessary Gemini API calls.

### Preparation

Instead of separately generating HR, technical, project, and system-design preparation, the application uses one consolidated **Preparation Agent** generation call.

### Interview Evaluation

Evaluation and coaching are combined into a single **Evaluator + Coach Agent**.

The evaluator is called directly by the code for **every** answer (it is not a tool the orchestrator may skip). The orchestrator receives its result and only picks the next question tool. This guarantees every answer is scored and reduced LLM calls per answer from 5 to 4.

### Question Tools

Each selected question tool performs one focused LLM generation.

### Short Task Prompts

The step-by-step rules live once in the orchestrator's system prompt (`graph.py`). The task sent from `main.py` for each request only contains that request's data, which cut prompt size per answer by about 23%.

### Retry Handling

Automatic Gemini retries are disabled.

If the Gemini API returns a quota-related error, the application raises a clear error instead of repeatedly retrying the request.

### LangGraph Tool-Round Limit

The orchestrator has a maximum tool-round limit to prevent unnecessary tool-calling loops.

---

# 📊 Evaluation

`eval/run_eval.py` measures how well the system works, using the sample resume and job description in `samples/`.

```bash
python -m eval.run_eval --retrieval-only          # search quality, no API key needed
python -m eval.run_eval --sessions 3 --turns 8    # full evaluation with Gemini (~24 answers)
```

**Part A: Retrieval.** 28 labelled search queries (most worded differently from the document) compare dense (FAISS), sparse (BM25) and hybrid search using **hit@1**, **hit@3** and **MRR**.

**Part B: Interview.** A simulated candidate alternates strong answers (written by Gemini from the resume) and weak answers ("I don't know"). The script reports:

| Metric | What it shows |
|---|---|
| Score separation | Strong answers score higher than weak ones |
| Adaptation accuracy | Weak answer → easier/follow-up, strong answer → harder/same/new topic |
| Grounded questions % | Questions mention real skills from the resume or job description |
| Duplicate questions % | Questions too similar to an earlier one |
| Evaluator JSON OK % | Evaluator replies that were valid JSON |
| LLM calls, tokens, latency (p50/p95) per answer | Cost and speed |

If Gemini returns a temporary `503 high demand` error, the script waits and retries. Results are saved to `eval/results.json`.

---

# 🛠️ Tech Stack

| Technology                | Purpose                      |
| ------------------------- | ---------------------------- |
| **Python**                | Core application development |
| **FastAPI**               | Backend REST API             |
| **Streamlit**             | Interactive frontend         |
| **LangGraph**             | Agent orchestration          |
| **LangChain Core**        | LLM/tool integration         |
| **Google Gemini**         | LLM reasoning and generation |
| **Sentence Transformers** | Text embeddings              |
| **FAISS**                 | Vector similarity search     |
| **rank-bm25**             | Keyword search (hybrid RAG)  |
| **PyMuPDF**               | PDF text extraction          |
| **SQLite**                | Interview history storage    |
| **Pydantic**              | Request validation           |
| **Uvicorn**               | ASGI server                  |

---

# 📁 Project Structure

```text
Agentic_Ai_Interview_Coach/
│
├── backend/
│   ├── __init__.py
│   ├── agents.py
│   ├── config.py
│   ├── graph.py
│   ├── llm.py
│   ├── main.py
│   ├── memory.py
│   └── rag.py
│
├── frontend/
│   └── app.py
│
├── eval/
│   └── run_eval.py        # retrieval + interview evaluation
│
├── samples/
│   ├── sample_resume.pdf  # test resume used by the evaluation
│   └── sample_jd.pdf      # test job description
│
├── .env.example
├── requirements.txt
└── README.md
```

---

# 🔌 API Endpoints

### Health Check

```http
GET /health
```

Checks whether the backend is running.

---

### Prepare Interview

```http
POST /prepare
```

Accepts:

* Resume PDF
* Job Description PDF

The endpoint:

1. Extracts PDF text
2. Creates embeddings
3. Builds this session's FAISS + BM25 indexes
4. Retrieves relevant resume/JD evidence
5. Generates the preparation roadmap
6. Creates an interview session

---

### Start Interview

```http
POST /interview/start
```

Starts a mock interview for an existing session and generates the first question.

---

### Submit Interview Answer

```http
POST /interview/turn
```

Accepts:

```json
{
  "session_id": "session-id",
  "answer": "candidate answer"
}
```

The system evaluates the answer and determines the next interview question.

---

### Get Interview History

```http
GET /interview/{session_id}/history
```

Returns stored interview turns for the session.

---

### Final Feedback Report

```http
GET /interview/{session_id}/report
```

Analyses the whole interview (all questions, answers and evaluations) and returns:

* Overall score (0-10)
* Strongest areas
* Recurring weaknesses
* A prioritised improvement plan

The frontend calls it automatically when the interview ends, or when the user clicks **End interview & get feedback**.

---

### Reset Interview

```http
POST /reset/{session_id}
```

Clears the active in-memory interview session.

---

# ⚙️ Environment Variables

Create a `.env` file in the project root:

```env
LLM_PROVIDER=gemini
LLM_MODEL=gemini-3.5-flash-lite
GEMINI_API_KEY=YOUR_GEMINI_API_KEY

EMBEDDING_MODEL_NAME=all-MiniLM-L6-v2
TOP_K=4
MAX_INTERVIEW_QUESTIONS=10
```

You can use `.env.example` as a template.

---

# ▶️ Installation

### 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd Agentic_Ai_Interview_Coach
```

### 2. Create a virtual environment

Windows:

```powershell
python -m venv venv
venv\Scripts\activate
```

Linux/macOS:

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Copy:

```text
.env.example
```

to:

```text
.env
```

Then add your Gemini API key:

```env
GEMINI_API_KEY=your_api_key
```

---

# 🚀 Running the Application

The backend and frontend run separately.

### Terminal 1 — Start FastAPI

```bash
uvicorn backend.main:app --reload
```

The backend will run on:

```text
http://127.0.0.1:8000
```

### Terminal 2 — Start Streamlit

```bash
streamlit run frontend/app.py
```

Then open the Streamlit URL shown in the terminal.

---

# 🔐 Security Notes

Do not commit your `.env` file or expose your Gemini API key.

Add the following to `.gitignore`:

```gitignore
.env
venv/
__pycache__/
*.pyc
storage/
```

---

# 🎯 Project Highlights

This project demonstrates practical implementation of:

* Agentic AI
* LLM tool calling
* LangGraph orchestration
* Retrieval-Augmented Generation
* Vector similarity search
* Embeddings
* Multi-agent systems
* Adaptive question generation
* Persistent interview memory
* FastAPI backend development
* Streamlit frontend development
* REST API communication
* SQLite database integration
* LLM API error handling
* LLM call optimization

---

## 📌 Future Improvements

Possible extensions include:

* Voice-based interview interaction
* Speech-to-text
* Text-to-speech
* Authentication and user accounts
* Persistent session management
* More advanced vector databases
* Interview analytics dashboard
* Resume parsing improvements
* Support for multiple LLM providers
* Deployment using Docker and cloud infrastructure

---

## 📄 License

This project is intended for educational and portfolio purposes.
