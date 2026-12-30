
# CareerLens AI

**Know where your resume stands before a recruiter does.**

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Try%20CareerLens%20AI-6d5ce0?style=for-the-badge&logo=streamlit&logoColor=white)](https://careerlens-genai.streamlit.app/)

CareerLens AI compares your resume with a job description, shows the skill gaps, and helps you prepare for the interview. It is built with Python, Streamlit and Google Gemini.

## Live Demo

**[Launch CareerLens AI](https://careerlens-genai.streamlit.app/)**

The application is deployed on Streamlit Community Cloud and can be accessed directly from your browser without any installation.

## Features

| Module | What you can do |
|---|---|
| Resume analysis | Get a weighted match score, matching and missing skills, suggestions and interview questions, and download them as a PDF |
| Career chat | Ask about your resume or the job and see the retrieved sources |
| Mock interview | Answer 3, 5 or 10 questions at Easy, Medium or Hard level, get feedback and a PDF report |
| Career agent | Describe a goal and let the agent choose the right tools |

## How It Works

```mermaid
flowchart TD
    A[Resume PDF + Job description] --> B[Gemini structured analysis]
    B --> C[Match score and PDF report]
    A --> D[Text chunks]
    D --> E[Gemini embeddings]
    E --> F[FAISS index]
    F --> G[Career chat]
    F --> H[Career agent]
    B --> H
```

### Match Score

Gemini rates four areas from 0 to 100. The app then calculates the final score in Python.

| Area | Weight |
|---|---|
| Skills | 40% |
| Experience and projects | 30% |
| Job keywords | 20% |
| Education | 10% |

### Retrieval-Augmented Chat

Documents are split into 700-character chunks with a 100-character overlap. Each chunk is embedded with `gemini-embedding-001`. Vectors are normalized, so the FAISS inner product search gives cosine similarity. Up to 5 relevant chunks are passed to the model as context.

### Agent Tools

The agent uses Gemini function calling, with up to 5 rounds of tool use per request.

| Tool | Purpose |
|---|---|
| `get_resume_analysis` | Reads the existing analysis |
| `get_skill_gaps` | Lists matching and missing skills |
| `create_learning_roadmap` | Builds a 7, 15 or 30 day plan |
| `optimize_resume` | Suggests truthful resume improvements |
| `prepare_interview` | Fetches questions and hints |
| `search_documents` | Searches the resume and job description |

## Tech Stack

- Python
- Streamlit
- Google Gemini API
- Gemini Embeddings
- FAISS
- NumPy
- Pydantic
- PyPDF
- ReportLab

## Getting Started

You need Python 3.10 or newer and a Gemini API key from [Google AI Studio](https://aistudio.google.com/).

Clone the repository:

```bash
git clone https://github.com/rohankr08/CareerLens-AI.git
cd CareerLens-AI
python -m venv venv
```

Activate the environment on Windows:

```bash
venv\Scripts\activate
```

For macOS / Linux:

```bash
source venv/bin/activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

Create a `.env` file in the project folder:

```env
GEMINI_API_KEY=your_api_key
```

Run the app:

```bash
streamlit run app.py
```

## Project Structure

```
CareerLens-AI/
├── app.py              # Main app, analysis, RAG chat
├── mock_interview.py   # Interview flow and report
├── career_agent.py     # Agent and its tools
├── requirements.txt
├── .gitignore
└── README.md
```

## Concepts Implemented

- Generative AI
- Large Language Models
- Prompt Engineering
- Retrieval-Augmented Generation (RAG)
- Vector Embeddings
- Semantic Search
- Cosine Similarity
- Structured Outputs
- Agentic AI
- Function Calling
- Session State Management

## Privacy and Limitations

- Resume and job description text is sent to the Gemini API. Do not upload confidential information.
- Scanned or image-only PDFs are not supported.
- The vector index and chat history are kept only for the current session.
- Match and interview scores are AI estimates, not official ATS scores or hiring decisions.
- API rate limits may temporarily affect availability.
- The deployed application may take some time to start after inactivity.

## Future Improvements

- FastAPI backend
- User authentication
- Persistent vector storage
- Voice-based mock interviews
- OCR for scanned resumes

## Author

**Rohan Kumar** ([@rohankr08](https://github.com/rohankr08))
