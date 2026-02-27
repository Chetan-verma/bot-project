# ─────────────────────────────────────────────────────
#  Multi-stage Dockerfile for AI Chatbot
#  Runs both FastAPI (port 8000) and Streamlit (port 8501)
# ─────────────────────────────────────────────────────

# ── Stage 1: Base image with dependencies ────────────
FROM python:3.11-slim AS base

# Prevent Python from writing .pyc files and enable unbuffered stdout
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Install system dependencies needed by FAISS and sentence-transformers
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        build-essential \
        curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies first (cached if requirements.txt unchanged)
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# ── Stage 2: Application ────────────────────────────
FROM base AS app

WORKDIR /app

# Copy project code
COPY agent/          ./agent/
COPY database/       ./database/
COPY FAISS_RAG/      ./FAISS_RAG/
COPY Instructions/   ./Instructions/
COPY llm/            ./llm/
COPY state/          ./state/
COPY tools/          ./tools/
COPY dataset/        ./dataset/
COPY app.py          .
COPY streamlit_app.py .

# Create directory for SQLite database (runtime)
RUN mkdir -p /app/data

# Expose ports: FastAPI (8000) + Streamlit (8501)
EXPOSE 8000 8501

# Health check — ping the FastAPI health endpoint
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# ── Entrypoint ───────────────────────────────────────
# Start both services using a shell script
COPY <<'EOF' /app/start.sh
#!/bin/bash
set -e

echo "🚀 Starting FastAPI server on port 8000..."
uvicorn app:app --host 0.0.0.0 --port 8000 &
API_PID=$!

# Wait for API to be ready
echo "⏳ Waiting for API..."
for i in $(seq 1 30); do
    if curl -sf http://localhost:8000/health > /dev/null 2>&1; then
        echo "✅ API is ready!"
        break
    fi
    sleep 1
done

echo "🖥️  Starting Streamlit on port 8501..."
streamlit run streamlit_app.py \
    --server.port=8501 \
    --server.address=0.0.0.0 \
    --server.headless=true \
    --browser.gatherUsageStats=false &
STREAMLIT_PID=$!

echo ""
echo "═══════════════════════════════════════"
echo "  🤖 AI Chatbot is running!"
echo "  📡 API:       http://localhost:8000"
echo "  🖥️  Frontend:  http://localhost:8501"
echo "═══════════════════════════════════════"
echo ""

# Wait for either process to exit
wait -n $API_PID $STREAMLIT_PID
EOF

RUN chmod +x /app/start.sh

CMD ["/bin/bash", "/app/start.sh"]
