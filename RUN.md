# Halos AI — Run

## Prerequisites

- Python 3.11+
- Node.js 18+
- PostgreSQL 15+ with pgvector
- NVIDIA API key (free at https://build.nvidia.com)

## Setup

### Backend

```bash
# Create virtual environment
python -m venv venv
source venv/Scripts/activate   # git-bash
# .\venv\Scripts\activate      # PowerShell

# Install dependencies
pip install -r requirements.txt

# Install Playwright browser engine
playwright install chromium

# Copy and edit .env
cp .env.example .env
# Set NVIDIA_API_KEY and DB_HOST/DB_PORT/DB_NAME/DB_USER/DB_PASSWORD
```

### Database

```bash
# Create the database
psql -U postgres -c "CREATE DATABASE halos_f1;"
psql -U postgres -d halos_f1 -c "CREATE EXTENSION vector; CREATE EXTENSION pg_trgm;"
```

### Ingest Data (one-time, run in order)

```bash
source venv/Scripts/activate

cd backend 

python db_schema.py 

python rag_ingestion.py

python sql_ingestion.py --seasons 2021 2022 2023 2024 2025 2026 
```

### Frontend

```bash
cd frontend
npm install
cd ..
```

## Run

**Terminal 1 — Backend:**
```bash
source venv/Scripts/activate
cd backend && python app.py
```

**Terminal 2 — Frontend:**
```bash
cd frontend && npm run dev
```

Open **http://localhost:5173**

## API

```bash
# Health check
curl http://localhost:8000/api/v1/health

# Chat
curl -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Who won the 2025 Monaco GP?"}'
```
