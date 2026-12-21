# InsightForge

[![CI](https://github.com/MayankYadav-1/InsightForge/actions/workflows/ci.yml/badge.svg)](https://github.com/MayankYadav-1/InsightForge/actions/workflows/ci.yml)

**Live demo:** https://insightforge-tlr2.onrender.com (sample data only; see [Public demo mode](#public-demo-mode))

InsightForge is a local-first business data analysis workspace. Upload a CSV, inspect its quality, explore descriptive statistics and correlations, build interactive charts, and ask questions answered from real analysis tools. The optional AI layer uses an OpenAI-compatible Chat Completions endpoint; the app works without an API key using grounded local summaries.

## Quick start (Windows)

1. Install Python 3.11 or newer.
2. Open PowerShell in this folder and run:

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt
   Copy-Item .env.example .env
   uvicorn app.main:app --reload --env-file .env
   ```

3. Open [http://127.0.0.1:8000](http://127.0.0.1:8000).

You can run `docker compose up --build -d` (Docker Desktop required). This starts PostgreSQL, InsightForge, and a local Ollama model server. It binds the web app to localhost at [http://127.0.0.1:8001](http://127.0.0.1:8001) and stores database, uploaded files, and model files in persistent Docker volumes. The default port is 8001 so the Docker app can run beside a local development server; set `INSIGHTFORGE_PORT=8000` in `.env` to use port 8000 instead.

Download the model once after the containers start:

```powershell
docker compose exec ollama ollama pull qwen3:4b-instruct
docker compose exec ollama ollama pull nomic-embed-text
```

The chat model is the non-thinking `qwen3:4b-instruct`. The plain `qwen3:4b` tag always spends its token budget on hidden reasoning, so answers can come back empty. The second model turns notes and column descriptions into vectors for search (see below). If you skip it, set `EMBEDDING_MODEL=` (empty) in `.env` and InsightForge falls back to its built-in word-matching embedder.

The default `.env.example` configures the local model with no paid API key. `LLM_TIMEOUT_SECONDS` bounds the response wait for cold model startup (default 120 seconds); `OLLAMA_KEEP_ALIVE` keeps the model resident after a request (default 10 minutes). To use a hosted OpenAI-compatible provider instead, change `LLM_API_KEY`, `LLM_BASE_URL`, and `LLM_MODEL` in `.env`, then recreate the app container. Never commit `.env`.

## Screenshots

Sample data only. Everything runs on the local machine.

**Analysis: correlations and unusual rows**

![Analysis page with key relationships between numeric columns](docs/screenshots/analysis.png)

**Decision Radar: what changed, and which segment explains it**

![Decision Radar comparing monthly revenue by region](docs/screenshots/decision-radar.png)

**Question answered from the data and a saved note, with the source cited**

![Answer citing a saved note as S1](docs/screenshots/cited-answer.png)

## Architecture

**When you upload a CSV or add a note**

```mermaid
flowchart LR
    B["Browser"] -->|"upload CSV"| API["FastAPI app"]
    API --> AN["Profile, clean, analyse<br/>pandas, scikit-learn, SciPy"]
    API --> FILES["Originals and exports<br/>files on disk"]
    API --> PG[("PostgreSQL<br/>catalog and rows")]
    API -->|"column descriptions and notes"| EMB["Embedder<br/>nomic-embed-text or local-hash"]
    EMB -->|"768-dimension vectors"| VEC[("pgvector<br/>HNSW index")]
```

**When you ask a question**

```mermaid
flowchart LR
    Q["Question"] --> RET["Retrieve the closest chunks<br/>above the score cut-off"]
    RET -->|"similarity search"| VEC[("pgvector")]
    RET --> LLM["LLM via Ollama"]
    LLM -->|"calls"| TOOLS["Predefined analysis tools<br/>no arbitrary SQL"]
    TOOLS -->|"computed results"| LLM
    LLM --> ANS["Validated answer<br/>with cited sources"]
```

Uploads are profiled and described in plain sentences, and those descriptions plus your notes are embedded and stored next to the data in PostgreSQL. A question retrieves the closest chunks, then the model answers by calling fixed analysis functions on the real data, never by writing SQL, and every answer lists the sources it used. With no LLM configured, the answer is a grounded local summary.

## What it does

- CSV upload with size, row, and column limits; safe, generated dataset IDs
- Type-aware data profiling, missing-value and duplicate checks
- Optional missing-value imputation and duplicate removal, preserving the original upload
- Summary statistics, numeric correlations, categorical counts, and grouped metrics
- Anomaly detection: deterministic IQR and Z-score checks, plus Isolation Forest for multivariate outliers over selected numeric columns
- Named SciPy procedures (Shapiro-Wilk normality, Welch two-group comparison, and Spearman rank correlation) with sample sizes and interpretation caveats
- **Decision Radar:** compare recent and prior business periods, quantify KPI movement, and rank the regions/products contributing to the change
- Interactive Plotly charts for distributions, categories, and relationships
- Deterministic analysis tools the assistant can call (overview, columns, value counts, correlation, grouped metrics)
- Dataset catalog and flexible records stored in PostgreSQL (`JSONB` rows); SQLAlchemy models and Alembic migrations version the schema, while CSV originals and cleaned exports remain on disk
- Validated assistant response format with findings, computed evidence, recommendations, and follow-up questions; the model can only call predefined data-analysis tools (no arbitrary SQL execution)
- Responsive browser interface, readiness and Prometheus metrics endpoints, JSON logs, structured errors, and configurable limits

The landing page includes a synthetic sales scenario with a deliberately weakening region, so the Decision Radar can be explored immediately without preparing a file. It demonstrates how the tool attributes an observed change; it does not claim a real company result or prove a cause.

## Notes and search

A CSV holds numbers but not the reasons behind them. If west orders fell because a promotion ended, nothing in the file says so. Each dataset has a Notes panel for that kind of context.

When you upload a dataset, InsightForge writes a short description of it and of every column (type, range, examples, missing values). Those descriptions and your notes are split into chunks of about 900 characters, embedded, and stored in PostgreSQL with pgvector, using an HNSW index for cosine similarity. When you ask a question, the four closest chunks above a score cut-off are passed to the model next to the analysis tools, and the answer cites them as [S1], [S2]. The sources are listed under the answer so you can check them. Without an LLM configured, the answer still points to a matching note.

The search box at the top searches notes and column descriptions across all datasets.

Embeddings come from any OpenAI-compatible `/embeddings` endpoint. The Docker setup uses `nomic-embed-text` through Ollama, so nothing leaves your machine. Vectors are 768 dimensions; a model with a different size is rejected with a clear error instead of being stored. Each vector records the model that made it, and search only compares vectors from the current model. After switching models, call `POST /api/knowledge/reindex`.

With no embedding model set, a hashing embedder built on scikit-learn is used instead. It needs no download, which keeps the no-Docker quick start and the tests working, but it matches words, not meaning.

`scripts/eval_retrieval.py` measures retrieval on the sample dataset with 15 test notes and 63 questions. Each question has exactly one correct source (a note, a column description or the dataset overview), and the notes include near neighbours such as two price changes and two store problems, so the right one has to beat a close rival. 29 questions reuse the words of the answer; 34 are paraphrases written to avoid them. The table shows how often the correct source was ranked first (recall@1), in the top three and in the top five:

| Embedder | Question type | recall@1 | recall@3 | recall@5 |
|---|---|---|---|---|
| local-hash | shares words (29) | 0.90 | 1.00 | 1.00 |
| local-hash | paraphrase (34) | 0.15 | 0.35 | 0.44 |
| local-hash | all (63) | 0.49 | 0.65 | 0.70 |
| nomic-embed-text (Ollama) | shares words (29) | 0.97 | 1.00 | 1.00 |
| nomic-embed-text (Ollama) | paraphrase (34) | 0.79 | 0.88 | 0.94 |
| nomic-embed-text (Ollama) | all (63) | 0.87 | 0.94 | 0.97 |

Word matching misses most paraphrases, such as "deliveries stopped because the depot relocated" for a note about a warehouse move; nomic-embed-text ranked it first, and in total 55 of the 63 questions had the right source first, against 31 for local-hash. Its remaining misses are mostly questions about plain columns, for example "how many items were sold in each order" for the `units` column: those descriptions are made of statistics, not meaning, so they are the weakest to match.

The notes and questions were written by the project author for one small dataset, so this is a check that retrieval works and a way to compare embedders, not a benchmark. The cut-off is not applied here, only the ranking. To run it yourself with the Docker setup, run the script inside the app container, where it can reach Ollama: `docker compose exec -e EMBEDDING_MODEL=nomic-embed-text -e EMBEDDING_BASE_URL=http://ollama:11434/v1 -e EMBEDDING_API_KEY=ollama insightforge python scripts/eval_retrieval.py`. Leave the `-e` options out to run it with local-hash.

The score cut-off is 0.2 for local-hash, where matches on the test notes scored 0.28 to 0.38 and the next best results 0.16 or less. For semantic models it starts at 0.45, because they give unrelated text higher scores too. Set `RAG_MIN_SCORE` to tune it.

Notes are stored with the dataset and deleted with it. Retrieved text is passed to the model as data, and the system prompt tells it not to follow instructions found in notes or cell values.

## API overview

Interactive OpenAPI docs are available at `/docs`.

- `GET /api/health`
- `GET /api/metrics` — Prometheus request count and latency metrics
- `GET /api/datasets`
- `POST /api/datasets` — multipart CSV upload
- `GET /api/datasets/{id}/profile`
- `POST /api/datasets/{id}/clean`
- `GET /api/datasets/{id}/analysis`
- `POST /api/datasets/{id}/chart`
- `POST /api/datasets/{id}/analysis/anomalies`
- `POST /api/datasets/{id}/analysis/statistical-test` (supported names: `normality_shapiro`, `two_group_ttest`, `spearman`)
- `POST /api/datasets/{id}/analysis/decision-brief`
- `POST /api/datasets/{id}/ask` (response includes `sources` used for citations)
- `GET /api/datasets/{id}/notes`, `POST /api/datasets/{id}/notes`, `DELETE /api/datasets/{id}/notes/{note_id}`
- `GET /api/search?q=...&dataset_id=...` (dataset_id is optional; without it all datasets are searched)
- `POST /api/knowledge/reindex`
- `DELETE /api/datasets/{id}`

## Data and limitations

This is a single-user local application. Uploaded CSVs are stored on disk and are not sent to an LLM unless you enable the optional provider; only the question, column metadata, and compact tool results are sent. Docker Compose runs PostgreSQL and stores dataset records as JSONB so arbitrary CSV schemas can be supported. For a no-Docker quick start, the same storage layer uses local CSV and JSON files. The app is designed for localhost use and does not include user accounts or multi-tenant authorization.

## Public demo mode

Set `INSIGHTFORGE_DEMO_MODE=true` to run a read-only copy that is safe to put on a public URL. On the first start with an empty database it loads `sample_revenue.csv` and one sample note, and the app opens straight on that dataset. Uploads, cleaning, note changes, deletes and reindexing are refused with HTTP 403, so a visitor cannot store or remove anything. Charts, Decision Radar, search and questions still work. A banner tells visitors it is a demo.

Answers from the AI model need an Ollama server. A hosted demo without one falls back to the local analysis summaries.

The live demo runs on Render's free web service with a Neon Postgres database (pgvector enabled). It sleeps after 15 minutes without traffic, so the first visit can take about a minute to wake up. AI answers are off there because no Ollama server is attached; Decision Radar, charts and the analysis views run on the real sample data.

## Verify the project

Run the fast analysis checks from the project folder:

```powershell
pytest -q
```

The tests cover statistics, anomaly methods, Decision Radar attribution, validated assistant output, invalid-column handling, chunking, notes, search, citations and the embedding client. One test runs the notes and search flow against a real PostgreSQL database with pgvector; it is skipped unless you point it at one:

```powershell
docker run -d --name insightforge-test-db -e POSTGRES_PASSWORD=test -p 5433:5432 pgvector/pgvector:pg17
$env:INSIGHTFORGE_TEST_DATABASE_URL = "postgresql://postgres:test@localhost:5433/postgres"
pytest -q
docker rm -f insightforge-test-db
```

Database persistence is exercised by running the Docker stack and checking `/api/health`; PostgreSQL schema changes apply through Alembic at app startup. Existing unversioned InsightForge tables are preserved and recorded in the initial migration.

## Design notes

The analysis path is deterministic and computes all returned numeric evidence from the uploaded dataset. The LLM may phrase those results, but it cannot run generated SQL or access arbitrary files. Statistical tests report their sample size and avoid claiming causation. Routes, analysis functions, the assistant and the storage layer live in separate modules. The browser app and the backend ship together as one service.
