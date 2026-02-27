# Setup Guide — AI Chatbot

Complete steps to get this project running from scratch. Follow them in order.

---

## Step 1: Clone the repo

```bash
git clone https://github.com/Chetan-verma/bot-project.git
cd bot-project
```

---

## Step 2: Create a virtual environment

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**Mac/Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

You should see `(venv)` at the start of your terminal prompt.

---

## Step 3: Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

This installs FastAPI, Streamlit, LangChain, LangGraph, FAISS, Groq, and everything else the project needs. Takes a few minutes on first run.

---

## Step 4: Get a Groq API key

1. Go to https://console.groq.com/keys
2. Sign up (free) or log in
3. Click **Create API Key**
4. Copy the key

---

## Step 5: Create the .env file

Create a file called `.env` in the project root (same folder as `app.py`):

```
GROQ_API_KEY=gsk_your_actual_key_here
```

**Important:** Don't put quotes around the key. Don't commit this file to git (it's already in `.gitignore`).

---

## Step 6: Add your documents for RAG

Put your PDF or text files in the `dataset/` folder. These are the documents the chatbot will search through when answering questions.

Example:
```
dataset/
├── attention_paper.pdf
├── transformer_notes.txt
└── ml_handbook.pdf
```

---

## Step 7: Build the FAISS vector index

```bash
python FAISS_RAG/rag_pipeline.py
```

This reads all files from `dataset/`, chunks them, creates embeddings, and saves the FAISS index to `FAISS_RAG/vectorstore/db_faiss/`.

You only need to do this once. Re-run it if you add new documents.

**Expected output:**
```
Loading documents...
Splitting into chunks...
Creating embeddings...
Saving FAISS index...
Done! Index saved to FAISS_RAG/vectorstore/db_faiss/
```

---

## Step 8: Start the API server

```bash
python app.py
```

This starts the FastAPI backend on http://localhost:8000

**Expected output:**
```
INFO:     Uvicorn running on http://0.0.0.0:8000
INFO:     orchestrator ready
```

Leave this terminal running. Open a **new terminal** for the next step.

---

## Step 9: Start the Streamlit frontend

In a new terminal (make sure venv is activated):

```bash
streamlit run streamlit_app.py
```

**Expected output:**
```
  You can now view your Streamlit app in your browser.
  Local URL: http://localhost:8501
```

---

## Step 10: Use the chatbot

1. Open http://localhost:8501 in your browser
2. Click **✨ New Chat** in the sidebar
3. Type a message and hit Enter
4. You'll see the AI response along with an execution trace showing which tools were used

---

## Running with Docker (alternative)

If you prefer Docker over steps 2-9:

```bash
# build and start everything
docker-compose up --build

# or without compose
docker build -t ai-chatbot .
docker run -p 8000:8000 -p 8501:8501 -e GROQ_API_KEY=your_key ai-chatbot
```

Then open http://localhost:8501

---

## Running tests

```bash
pytest tests/test_unit.py -v
```

---

## Troubleshooting

### "GROQ_API_KEY not found"
→ Make sure your `.env` file is in the project root and the key is correct.

### "No FAISS index found"
→ Run `python FAISS_RAG/rag_pipeline.py` first (step 7).

### "Connection refused" on Streamlit
→ Make sure the API server (step 8) is running in another terminal.

### "ModuleNotFoundError"
→ Make sure your virtual environment is activated (`venv\Scripts\activate`).

### Port already in use
→ Kill the old process or change the port:
```bash
# API on different port
uvicorn app:app --port 8001

# Streamlit on different port
streamlit run streamlit_app.py --server.port 8502
```

If you change the API port, also update the `API` variable in `streamlit_app.py` or set it via env:
```bash
set API_BASE=http://localhost:8001    # windows
export API_BASE=http://localhost:8001  # mac/linux
```

---

## What's running where

| Service | URL | What it does |
|---------|-----|-------------|
| FastAPI | http://localhost:8000 | Backend API |
| Swagger docs | http://localhost:8000/docs | Interactive API testing |
| Streamlit | http://localhost:8501 | Chat frontend |

---

## File checklist

Before running, make sure you have:

- [ ] `.env` with your `GROQ_API_KEY`
- [ ] Documents in `dataset/`
- [ ] FAISS index built (`FAISS_RAG/vectorstore/db_faiss/index.faiss` exists)
- [ ] Dependencies installed (`pip install -r requirements.txt`)

---

## Pushing to GitHub

### First time — create the repo

1. Go to https://github.com/new
2. **Repo name:** `bot-project` (or whatever you want)
3. Leave everything else empty — no README, no .gitignore, no license (we already have ours)
4. Click **Create repository**

### First time — initial push

```bash
cd "C:\Users\verma\Desktop\bot's project"

git init
git add .

# check that .env is NOT listed — .gitignore should handle it
git status

git commit -m "initial commit: AI chatbot with FastAPI, Streamlit, LangGraph"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/bot-project.git
git push -u origin main
```

### After making changes — push updates

This is what you'll do day to day:

```bash
git add .
git status                    # check what's staged
git commit -m "describe what you changed"
git push
```

### Useful git commands

```bash
git status                    # what's changed?
git diff                      # exact line-by-line changes
git log --oneline -10         # last 10 commits
git pull                      # pull latest from github
git stash                     # temporarily save uncommitted changes
git stash pop                 # bring them back
```

---

## Setting up CI/CD (GitHub Actions)

The project has a CI/CD pipeline at `.github/workflows/ci-cd.yml` that runs on every push.

### Add Docker Hub secrets

1. Go to your repo on GitHub
2. **Settings** → **Secrets and variables** → **Actions**
3. Click **New repository secret**
4. Add these:

| Secret name | Value |
|-------------|-------|
| `DOCKER_USERNAME` | Your Docker Hub username |
| `DOCKER_PASSWORD` | Docker Hub access token ([create here](https://hub.docker.com/settings/security)) |

### What the pipeline does on every push

```
Lint (flake8, black, isort)
  → Test (pytest)
    → Build Docker image
      → Push to Docker Hub (main branch only)
```

Check the **Actions** tab on your GitHub repo to see runs.

---

## Working with branches (optional)

If you want to keep `main` stable and work on features separately:

```bash
# create a branch for your feature
git checkout -b feature/add-new-tool

# work on it, commit as usual
git add .
git commit -m "add weather tool"
git push -u origin feature/add-new-tool

# then go to GitHub and open a Pull Request to merge into main
```

After the PR is merged:

```bash
git checkout main
git pull
git branch -d feature/add-new-tool    # clean up local branch
```
