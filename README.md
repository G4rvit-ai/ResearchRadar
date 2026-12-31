# ResearchRadar

ResearchRadar is a local-first research discovery application that pairs a React + Vite frontend with a FastAPI backend over traditional NLP. It uses the Hugging Face `CShorten/ML-ArXiv-Papers` training split, validates title/abstract fields, removes empty and duplicate papers, and assigns stable content-based identifiers.

## Features

- Modern, responsive React interface with hash-based routes for Home, RAG Assistant, Search, Topic Explorer, Keyword Explorer, Analytics, Saved Papers, and About.
- Conservative scientific-text preprocessing that preserves terms such as BERT, CNN, RNN, LSTM, NLP, and Transformers.
- Sparse unigram/bigram TF-IDF indexing with configurable title boosting.
- Query and paper-to-paper cosine similarity without constructing a corpus-wide pairwise matrix.
- Search results with safe query-term highlighting, optional LDA topic filtering, and optional pseudo-relevance-feedback query expansion that shows the terms it adds.
- Configurable LDA topic modelling with keywords, counts, and paper exploration.
- Corpus-aware per-paper keywords: each paper's strongest stopword-filtered unigram TF-IDF terms from the saved index.
- Lightweight extractive RAG: retrieve relevant papers, rank abstract sentences against the question, diversify evidence across sources, report query-term coverage, and return source-cited evidence without an LLM, API key, or external text transmission.
- Saved papers reading list stored in the browser with client-side CSV and Markdown export.
- Optional `MiniBatchKMeans` experiment in `src/clustering.py`, surfaced in analytics when cluster labels exist.

## Setup and reproducible workflow

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/download_dataset.py --max-documents 1000  # bounded inspection sample
python scripts/build_models.py  # bounded 5,000-paper laptop-safe default
python scripts/build_clusters.py --clusters 10       # optional clustering experiment
```

Start the API (it serves the built frontend when `frontend/dist/` exists):

```bash
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

For frontend development, run the Vite dev server in a second terminal. It proxies `/api` requests to `http://127.0.0.1:8000`:

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. To build the production bundle and serve everything from FastAPI on port 8000:

```bash
cd frontend
npm run build
cd ..
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000`. Interactive API documentation is available at `/docs`. Run the test suite with:

```bash
python -m pytest -q
```

On an 8 GB MacBook Air, the build command defaults to a bounded 5,000-paper sample. Increase the corpus size explicitly and gradually; a 12,000-paper run was also tested. **Do not use full-corpus mode on this laptop unless you intentionally accept the memory and runtime cost.** To request it, explicitly pass `--max-documents 0`; this is not the default. Bounded commands use Hugging Face streaming and do not materialize all 117k rows. Model artifacts are stored under `models/`; the dataset is stored under `data/processed/`, and both are ignored by Git.

## Legacy Streamlit dashboard

The original Streamlit dashboard remains in `app.py` as a compatibility layer and is still exercised by the legacy tests. It is not required for the primary React + FastAPI experience. To run it after installing `requirements.txt`:

```bash
streamlit run app.py
```

## Public VPS deployment (Docker Compose)

The Compose setup builds the React frontend, serves it from the FastAPI container, and publishes it through Caddy, which obtains and renews HTTPS certificates for your domain and requires HTTP Basic Authentication. The app container is not published directly to the internet. App containers run as a non-root user with read-only model/data mounts, resource limits, and a health check. **A VPS and a domain are not included or provisioned by this repository.** For the current corpus, use a Linux VPS with at least 2 vCPUs and 4 GB RAM; configure the domain's DNS A record to point to the VPS and allow inbound TCP ports 80 and 443 (UDP 443 is optional for HTTP/3).

Build the artifacts before deployment, using the bounded defaults:

```bash
python scripts/build_models.py
```

Clone this repository on the VPS, then transfer the ignored artifacts from the machine where you built them. Replace `USER` and `VPS_HOST` with your SSH account and server address:

```bash
rsync -avR data/processed/papers.parquet models/tfidf/ models/lda/ artifacts/metadata.json \
  USER@VPS_HOST:/path/to/ResearchRadar/
```

On the VPS, configure the domain and password hash. Generate a bcrypt hash without putting the password in shell history:

```bash
docker run --rm -it caddy:2-alpine sh -c \
  'read -s -p "Choose the site password: " password; printf "\n"; caddy hash-password --algorithm bcrypt --plaintext "$password"'
```

Copy the example environment file and edit it. Put the generated hash in single quotes because it contains dollar signs; do not commit `.env`:

```bash
cp .env.example .env
nano .env
```

Set `RR_DOMAIN` to the DNS name pointed at the VPS, choose `RR_BASIC_AUTH_USER`, and set `RR_BASIC_AUTH_HASH` to the generated hash. Then build and start the services:

```bash
docker compose up -d --build
docker compose ps
docker compose logs -f
```

Visit `https://YOUR_DOMAIN` and sign in with the configured username and password. Caddy needs the domain's DNS record to resolve to the VPS and ports 80/443 to be reachable to provision HTTPS. To deploy later code updates, run `git pull --ff-only` and `docker compose up -d --build` on the VPS. Back up `data/processed/`, `models/`, `artifacts/`, and the Docker-managed Caddy volumes; these are not stored in Git.

Configuration can be supplied through `RESEARCHRADAR_MAX_FEATURES`, `RESEARCHRADAR_LDA_DOCUMENTS`, `RESEARCHRADAR_N_TOPICS`, and `RESEARCHRADAR_TITLE_WEIGHT`, or by script flags such as `--max-features`, `--lda-documents`, `--topics`, and `--title-weight`. The default title weight is 2, represented by repeating normalized title text before vectorization; title weight is bounded from 1 to 10 to prevent accidental corpus expansion. By default, LDA topic counts and paper lists describe its bounded training subset; TF-IDF search still covers every processed paper. Add `--assign-all-topics` when you intentionally want batched LDA assignments for every processed paper. Set `RESEARCHRADAR_CORS_ORIGINS` to a comma-separated list if the frontend is hosted on a different origin during development.

## Extractive RAG assistant

The RAG Assistant reuses the saved TF-IDF index to retrieve the most relevant papers, splits their abstracts into candidate sentences, and ranks those sentences by cosine similarity to the question. It limits how many sentences one paper can contribute so several sources can appear, and it reports query-term coverage and the matched terms present in the selected evidence. It presents the selected original sentences with numbered citations to the retrieved paper titles and relevance scores. It does not generate or paraphrase claims, call a hosted API, download a language model, or send paper text outside the machine. The cited excerpts are evidence, not a fluent generated summary; sentence-boundary splitting and lexical TF-IDF retrieval can miss relevant evidence phrased with different vocabulary.

Search also offers an optional query-expansion toggle. It uses classic pseudo-relevance feedback: strong terms from the highest-scoring documents are blended into the query and the corpus is re-ranked. Stopwords, generic research verbs, and multi-word terms that do not appear in at least two feedback papers are excluded, and the UI lists the added terms so the expansion remains inspectable.

## Architecture

- `frontend/` contains the React 18 + Vite single-page app. `src/lib/api.js` wraps `/api` calls, `src/lib/hooks.js` handles hash routing and session/local storage, and pages are under `src/pages/`.
- `api/main.py` exposes the JSON API and serves `frontend/dist` when built. `api/service.py` validates and caches the processed corpus, TF-IDF index, LDA model, cluster labels, and metadata, rebuilding when artifact files change.
- `dataset_loader.py` handles Hugging Face access and cleaning. `preprocessing.py` provides normalization and tokenization. `tfidf_engine.py` persists the sparse index and vectorizer and serves corpus-aware document keywords. `similarity_engine.py` performs only one query/document sparse comparison at a time. `query_expansion.py` implements transparent pseudo-relevance feedback. `highlighting.py` safely highlights query terms in rendered snippets. `topic_modeling.py` limits LDA fitting to a configurable subset. `search_engine.py` is the service facade with small in-memory caches for keywords and recommendations. `rag_engine.py` retrieves papers and ranks their original abstract sentences as evidence, `export.py` formats saved reading lists for the legacy app, and the React frontend handles modern CSV/Markdown export client-side.

The Docker image builds the frontend in a Node stage and installs only the runtime dependencies from `requirements-app.txt`; `requirements.txt` keeps the dataset-building, legacy Streamlit, and test dependencies for local development. API and legacy app tests that need local artifacts skip automatically when those ignored artifacts have not been built.

## Dataset, attribution, and limitations

Source: [CShorten/ML-ArXiv-Papers](https://huggingface.co/datasets/CShorten/ML-ArXiv-Papers), accessed with the Hugging Face `datasets` library. Review the dataset card and repository license before redistribution; this project does not redistribute the raw corpus. The documented fields do not reliably provide authors, dates, citations, or paper URLs, so none are fabricated. Search is primarily lexical TF-IDF retrieval, not a semantic embedding system. No search accuracy is claimed because the corpus contains no relevance labels.

## Demonstration queries

- `deep learning for medical image classification`
- `natural language processing in education`
- `sentiment analysis using machine learning`
- `neural networks for anomaly detection`
