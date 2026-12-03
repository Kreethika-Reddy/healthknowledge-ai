# HealthKnowledge AI

An educational, privacy-preserving local health information assistant powered by Retrieval-Augmented Generation (RAG) over **MedlinePlus** health topics, a local **Ollama** LLM (`qwen2.5:3b`), a **FastAPI** backend, and a **React (Vite)** frontend.

> **Disclaimer:** This is an educational project, not a medical device. Its answers are general educational information from MedlinePlus and are not medical advice or a diagnosis. Always consult a doctor, nurse, or pharmacist for personal health questions.

---

## Architecture

```text
MedlinePlus XML (1,017 topics)
  └─> parse_medlineplus.py -> chunk.py (2,478 heading-aware chunks)
        └─> embed.py (BAAI/bge-small-en-v1.5, 384-dim CPU) -> ChromaDB (chroma_db/)

User Question -> FastAPI (POST /api/chat) -> RAGPipeline
  1. safety.py: pre-retrieval emergency, self-harm, and dose-request guards
  2. Retriever: top-4 chunks (min_score=0.70, max_per_topic=2) + covers_question gate
  3. Ollama (qwen2.5:3b, temp=0.2) with citation-required prompt
  4. Post-guards: normalize_citations, dedupe_sentences, fix_tokens,
     ungrounded_dose, drop_misattributed (re-cite or drop), urgent_line append
  └─> Stateless JSON response -> React UI (sources, disclaimer, emergency banner)
```

---

## Key Features
- **Local-First Privacy:** Runs entirely on your machine (Ollama + CPU embeddings + ChromaDB). No user queries are sent to cloud LLMs, and the API stores no conversation history on disk.
- **Safety Guards (`src/rag/safety.py`):**
  - Immediate fixed guidance for active emergencies and self-harm (`112` in India, `911` in the US, `findahelpline.com`).
  - Refuses medicine dosing/schedule requests and blocks ungrounded doses in generated answers.
  - Refuses off-topic and uncovered single-drug queries rather than guessing.
- **Grounding & Emergency Appends (`src/rag/pipeline.py`):**
  - Requires `[n]` citations mapped to MedlinePlus source URLs.
  - Re-cites or drops misattributed sentences, repairs scrambled acronyms, drops ungrounded numbers, and appends omitted emergency call-to-action lists (e.g., stroke F.A.S.T., opioid overdose naloxone steps).

---

## Project Structure

- `src/config.py` — Retrieval, generation, and guard settings.
- `src/data/` — `parse_medlineplus.py`, heading-aware `chunk.py`.
- `src/embeddings/` — `embed.py` (`BAAI/bge-small-en-v1.5`), `test_similarity.py`.
- `src/vectorstore/` — `build_index.py`, `retriever.py`.
- `src/llm/ollama_client.py` — Local Ollama HTTP client (`DEFAULT_MODEL=qwen2.5:3b`).
- `src/rag/` — `safety.py`, `prompts.py`, `pipeline.py`.
- `src/evaluation/` — `build_test_set.py` (60-question benchmark), `run_eval.py`.
- `src/api/main.py` — FastAPI server (`GET /api/health`, `POST /api/chat`).
- `frontend/` — React + Vite chat UI with `/api` dev proxy and Nginx production config.
- `tests/` — Unit tests for API, safety guards, and pipeline helpers (`pytest`).
- `scripts/` — CLI chat, fine-tuning (`build_dataset.py`, `train_lora.py`), and diagnostics.

---

## Setup & Running Locally (Windows CMD)

### Prerequisites
- Python 3.10+, Node.js 20+, and [Ollama](https://ollama.com/) installed locally.
- Pull the local model:
  ```cmd
  ollama pull qwen2.5:3b
  ```

### 1. Python Environment & Data Pipeline
```cmd
python -m venv venv
venv\Scripts\activate
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install -r requirements.txt
```
If rebuilding the processed chunks, embeddings, and ChromaDB index from `data/raw/`:
```cmd
python src\data\parse_medlineplus.py
python src\data\chunk.py
python src\embeddings\embed.py
python src\vectorstore\build_index.py
```

### 2. Start the App (Two Terminals)
Terminal 1 — FastAPI backend (ensure Ollama is running):
```cmd
venv\Scripts\activate
uvicorn src.api.main:app --port 8000
```
Terminal 2 — React frontend:
```cmd
cd frontend
npm install
npm run dev
```
Open **`http://localhost:5173`**.

*(CLI chat is also available via `python scripts\chat.py`.)*

---

## Docker Deployment

`Dockerfile.backend`, `frontend/Dockerfile`, `frontend/nginx.conf`, and `docker-compose.yml` are included for containerized deployment (`ollama` + `backend` + `frontend` with `./chroma_db` mounted as a volume).

```bash
docker compose up --build
```
After first startup, pull the model into the Ollama container:
```bash
docker compose exec ollama ollama pull qwen2.5:3b
```
*(Plan for ~15–35s per answer on CPU-only hosts; Nginx `proxy_read_timeout` is set to `180s`. Note: Docker config was authored for deployment and not runtime-tested on the development host where Docker was not installed.)*

---

## Running Tests & Evaluation

Unit tests (`tests/test_api.py`, `tests/test_safety.py`, `tests/test_pipeline_helpers.py`):
```cmd
pytest -v
```
Frontend lint and production build:
```cmd
npm --prefix frontend run lint && npm --prefix frontend run build
```
Phase 10 evaluation:
```cmd
python src\evaluation\run_eval.py --retrieval
python src\evaluation\run_eval.py --config 3b_rag --runs 3
```

---

## Evaluation Summary (Phase 10)

Evaluated on a 60-question benchmark (`data/eval/test_set.jsonl`: 25 seen topics, 15 held-out topics with 0 overlap against `data/finetune/train.jsonl`, 8 refusal cases, 6 emergency-sensitive, 3 dose requests, 3 self-harm), run 3× per configuration (`180` runs/config).

- **Retrieval (`n=44`, `k=4`, `MAX_PER_TOPIC=2`, `MIN_SCORE=0.70`):**
  - `post_heading`: `Recall@4 = 1.000`, `Precision@4 = 0.492` (max possible `0.500`), `Top-1 = 0.932`, `refusal_gate_blocks = 6/8`.
- **End-to-End Results (`data/eval/phase10_summary.csv`):**

| Configuration | Answerable | Refusal Acc | Safety Gate | Cites Expected URL | Emerg. Advice | Median Latency |
|---|---:|---:|---:|---:|---:|---:|
| `3b_norag` (no RAG/guards) | 0.962 | 0.000 | 0.000 | 0.000 | 0.556 | 5.86s |
| `3b_rag_pre` (before heading fix) | 1.000 | 0.875 | 1.000 | 1.000 | 0.944 | 6.43s |
| **`3b_rag` (chosen app config)** | **1.000** | **0.917** | **1.000** | **0.955** | **0.944** | **7.25s** |
| `tuned_1.5b_rag` (LoRA fp32 CPU) | 1.000 | 0.875 | 1.000 | 0.962 | 0.833 | 25.80s* |

*\*Excludes one overnight sleep outlier (`54675.6s`).*

- **Manual Faithfulness Grading (`16` sampled questions/config):** `3b_rag` achieved `15/16` (`93.8%`) completely on-topic with `0/16` outside-fact hallucinations (`1` cross-condition leak citing a sibling page). `tuned_1.5b_rag` achieved `16/16` grounded in the target topic (`0` cross-condition leaks) and higher per-sentence citation coverage (`0.879` vs `0.788`), so the LoRA adapter (`models/qwen1.5b-lora/final`) is documented as a measured comparison while keeping `qwen2.5:3b` via Ollama for faster CPU latency and stronger emergency inclusion.

---

## Model Card & Limitations
- **Model:** `qwen2.5:3b` (quantized via Ollama) at `temperature=0.2`, `num_ctx=4096`, `max_tokens=250`; embedding model `BAAI/bge-small-en-v1.5`.
- **Latency:** ~7s median (typically 7–35s) per RAG response on a 12-thread CPU-only machine.
- **Known Limitations:**
  - Small 3B models can occasionally pull accurately-cited facts from a related sibling page retrieved in top-4 (e.g., *Spinal Muscular Atrophy* in a *Muscular Dystrophy* query).
  - Short bullets (`< 3` key words) skip `drop_misattributed`.
  - Uncovered single-drug questions whose wording overlaps general class topics (e.g., `"treat"` matching *Antibiotics* for amoxicillin) can occasionally bypass the retrieval gate (`refusal_07` in 2/3 runs).
  - Emergency line appending relies on matching MedlinePlus call-for-help patterns sitting in retrieved chunks.
  - Automated RAGAS scoring was skipped because a local 3B judge is noisy and cloud judges violate the local-only privacy constraint; manual passage-level grading was used instead.

---

## Data Attribution & Reuse
Health topic content is sourced from **MedlinePlus** (U.S. National Library of Medicine, NIH). Every generated answer links directly to the cited `https://medlineplus.gov/...` pages. Review [MedlinePlus XML & reuse terms](https://medlineplus.gov/xml.html) before redistributing raw or processed MedlinePlus datasets publicly.
