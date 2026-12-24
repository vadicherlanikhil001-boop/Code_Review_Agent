<<<<<<< HEAD
# AI Code Review Agent

A modular, multi-agent Python code review application that combines deterministic static analysis (`AST`, `Ruff`, `Bandit`) with optional LLM-based specialist review orchestrated sequentially through **LangGraph** and presented in a **Streamlit** UI.

Submitted Python code is **never executed**. When no LLM provider is running or configured, the system automatically falls back to **static-only analysis** and produces evidence-backed reports without arbitrary quality scores.

---

## Key Capabilities

- **Python-only static analysis:** Validates `.py` submissions safely and runs pure `ast.parse()`, `Ruff`, and `Bandit` without executing user code.
- **Four specialist agents (sequential):**
  - **Debug Analysis Agent** — AST syntax/exception checks + Ruff debug rules + optional LLM bug/edge-case review.
  - **Security Review Agent** — Bandit security scanning + optional LLM vulnerability/trust-boundary review.
  - **Code Quality Agent** — Ruff lint/style + AST nesting/complexity metrics + optional LLM maintainability review.
  - **Performance Analysis Agent** — AST nested-loop/branch metrics + Ruff `PERF*` checks + optional LLM efficiency review.
- **Strict static vs. LLM separation:** Static findings (`ruff`, `bandit`, `ast`) and LLM findings (`ollama`, future `anthropic`) are validated, stored, aggregated, and rendered separately.
- **Evidence verification:** Every finding requires source attribution and supporting evidence. Raw LLM findings that cite out-of-range lines or excerpts absent from the submitted code are rejected and counted transparently.
- **Static-only fallback & fault isolation:** An unavailable LLM provider or a failing static tool/agent does not crash the workflow or prevent sibling agents from completing.
- **Objective reporting:** Reports direct measurable counts only (lines, syntax validity, findings by severity/category/source, agent statuses, tool errors, limitations, duration) — **no arbitrary 0–100 score**. Exports to **Markdown** and **JSON**.

---

## Technology Stack

| Component | Purpose |
|---|---|
| **Python 3.13** | Runtime and standard-library `ast` parsing |
| **LangChain (`langchain`, `langchain-ollama`)** | LLM messaging and `ChatOllama` integration |
| **LangGraph (`langgraph`)** | Sequential `StateGraph` multi-agent orchestration |
| **Ollama** *(optional local/remote server)* | Local LLM backend for specialist reasoning |
| **Streamlit** | Web UI for submission, configuration, filtering, and downloads |
| **Pydantic v2** | Centralized config, schemas, and evidence validation |
| **Ruff** | Fast deterministic lint, style, and bug-pattern analysis |
| **Bandit** | Deterministic Python security scanning |
| **pytest** | Automated unit, integration, and evaluation testing |

---

## Architecture

```mermaid
flowchart LR
    Input["Python Source (.py)"] --> Validate["Input Validation & Safe Temp File"]
    Validate --> Tools["Shared Static Tools (AST, Ruff, Bandit)"]
    Tools --> Debug["Debug Agent"]
    Debug --> Security["Security Agent"]
    Security --> Quality["Quality Agent"]
    Quality --> Performance["Performance Agent"]
    Performance --> Aggregate["Aggregation, Deduplication & Sorting"]
    Aggregate --> Report["Markdown / JSON Reporting"]
    Report --> UI["Streamlit UI"]
```

### Component Overview

| Path | Responsibility |
|---|---|
| `app.py` | Streamlit entrypoint, input validation, workflow invocation, session-state management, and safe error handling. |
| `src/code_review_agent/config.py` | Frozen Pydantic `Settings` loaded from defaults or environment variables (`Settings.from_env()`). |
| `src/code_review_agent/exceptions.py` | Centralized exception hierarchy and error-formatting helpers. |
| `src/code_review_agent/logging_config.py` | Package-scoped structured logging (`text` or `json` format). |
| `src/code_review_agent/schemas.py` | Evidence-backed Pydantic models (`Evidence`, `Finding`, `CodeInput`, `AgentResult`, `ReviewMetrics`, `ReviewReport`). |
| `src/code_review_agent/tools/` | `safe_file.py` (size limits, path sanitization, automatic temp cleanup), `ast_tool.py`, `ruff_tool.py`, `bandit_tool.py`. |
| `src/code_review_agent/agents/` | `base.py` (`LLMClientProtocol`, evidence verifier, fault-isolated runner), `prompts.py`, and the four specialist agents. |
| `src/code_review_agent/llm/` | `base.py` (`BaseLLMProvider`), `factory.py` (`create_llm`), `ollama_provider.py` (`ChatOllama` + `/api/tags` check), `anthropic_provider.py` (future placeholder). |
| `src/code_review_agent/graph/` | `state.py` (`ReviewGraphState`) and `workflow.py` (sequential LangGraph `StateGraph` running shared tools once per review). |
| `src/code_review_agent/reporting/` | `aggregator.py` (conservative non-silent deduplication, severity sorting, objective metrics) and `formatter.py` (Markdown & JSON exports). |
| `src/code_review_agent/ui/` | `sidebar.py` (agent toggles, LLM toggle, safe status indicator) and `results.py` (metric cards, download buttons, 4 tabs). |

---

## Installation & Configuration (Windows PowerShell)

All commands assume you are inside `AI_Code_Review_Agent` using the existing `.venv`.

### 1. Verify existing virtual environment

```powershell
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m pip list
```

If dependencies ever need to be installed into a fresh environment:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install pytest
```

### 2. Optional: Ollama setup for LLM-backed reviews

Static-only review works without Ollama. To enable LLM reasoning:

1. Install Ollama from https://ollama.com/download and ensure the service is running.
2. Pull a model of your choice (no specific model is assumed to be pre-installed), for example:
   ```powershell
   ollama pull qwen2.5-coder:7b
   ```
3. Configure the provider and model via environment variables (see `.env.example` for all options):

```powershell
$env:CODE_REVIEW_LLM_PROVIDER = "ollama"
$env:CODE_REVIEW_ENABLE_LLM = "true"
$env:CODE_REVIEW_STATIC_ONLY_FALLBACK = "true"
$env:OLLAMA_HOST = "http://localhost:11434"
$env:CODE_REVIEW_OLLAMA_MODEL = "qwen2.5-coder:7b"
$env:CODE_REVIEW_OLLAMA_TIMEOUT_SECONDS = "60"
```

> **Note:** Automatic `.env` file loading is not included (`python-dotenv` is not installed). Set variables in your shell session or process environment.

---

## Running the Application

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

Open the local URL displayed by Streamlit in your browser, paste Python code (or upload a `.py` file), adjust sidebar settings if desired, and click **Review Code**. Use **Download Markdown Report** or **Download JSON Report** to export results.

---

## Testing & Linting

Run the complete test suite:

```powershell
.\.venv\Scripts\pytest.exe
```

Run an individual test module:

```powershell
.\.venv\Scripts\pytest.exe tests/test_tools.py
.\.venv\Scripts\pytest.exe tests/test_agents.py
.\.venv\Scripts\pytest.exe tests/test_llm_providers.py
.\.venv\Scripts\pytest.exe tests/test_workflow.py
.\.venv\Scripts\pytest.exe tests/test_reporting.py
.\.venv\Scripts\pytest.exe tests/test_evaluation.py
```

Run Ruff lint checks across source, tests, and the UI entrypoint:

```powershell
.\.venv\Scripts\ruff.exe check src tests app.py
```

All automated tests mock LLM interactions and do not require a running Ollama server or API key.

---

## Evaluation Methodology

Automated evaluation lives in `tests/test_evaluation.py` and intentionally separates:

1. **Deterministic static-analysis evaluation:** Runs live `AST`, `Ruff`, and `Bandit` against a curated Python corpus covering clean code, syntax errors, bare/empty exception handlers, `shell=True` subprocess usage, unused imports, nested loops, and mixed issues. Expected findings are checked directly as `(rule_id, line_start)` pairs.
2. **Mocked LLM verification-pipeline evaluation:** Uses a deterministic mock client returning both a grounded finding and an intentionally fabricated SQL-injection finding to verify that `verify_llm_findings()` preserves grounded claims, rejects fabricated claims, and records rejection counts transparently.
3. **Combined reporting evaluation:** Confirms static/LLM separation, severity sorting, Markdown section completeness, and standard-library JSON round-trip serialization.

**No fabricated LLM metrics:** This project does **not** report fabricated accuracy, precision, recall, or F1 scores for LLM reasoning. Real-world LLM evaluation requires running a chosen model against a labeled ground-truth dataset with human review.

---

## Safety Guarantees

- **No execution of user code:** Submitted Python source is parsed exclusively with `ast.parse()` and scanned as UTF-8 bytes in isolated temporary directories (`tempfile.TemporaryDirectory`) that are deleted immediately on exit or error.
- **Subprocess safety:** `Ruff` and `Bandit` run with `shell=False`, captured stdout/stderr, and configurable timeouts.
- **Input & size guardrails:** Rejects non-`.py` filenames, path-traversal components, empty/whitespace input, null bytes, invalid UTF-8, and inputs exceeding `CODE_REVIEW_MAX_SOURCE_BYTES` (default `200000` bytes).
- **Secret protection:** API keys are marked `repr=False`, excluded from Streamlit cache keys, and never rendered in the UI or reports.

---

## Known Limitations

- **Single-file analysis:** Static checks analyze one submitted Python file at a time (no cross-file import graph or repository-wide taint tracking).
- **No execution-based verification:** Because user code is never executed, runtime behavior, test suites, and real performance benchmarks are not verified.
- **Ruff security rules not enabled by default:** `pyproject.toml` selects `E, F, I, UP, B, SIM`; deterministic security scanning relies on Bandit unless `S*` rules are explicitly configured.
- **Local LLM hardware & reliability:** Running local Ollama models requires suitable RAM/VRAM/CPU. Smaller models may occasionally return malformed JSON or miss nuanced defects; the verification layer drops unverified claims but cannot guarantee semantic accuracy of an LLM's explanation for a real quoted line.
- **No live Ollama test in CI/sandbox:** Ollama provider behavior is verified against the installed `langchain-ollama` API signature using mocks rather than a live Ollama daemon.
- **Anthropic (Claude) not implemented yet:** `anthropic_provider.py` is a clean placeholder; `langchain-anthropic` is not installed.
- **Streamlit file uploader state:** Uploading a `.py` file supplies the initial default value for the editor widget, so pasting directly is recommended if you have already edited the text area in the same session.
- **Compiled graph reuse:** `build_review_workflow()` stores the resolved runtime client in a closure dictionary for single-run execution; invoke `run_review_workflow()` per review request rather than sharing one compiled instance across concurrent threads.

---

## Future Improvements (Not Yet Implemented)

- Full Anthropic (Claude) provider implementation after adding `langchain-anthropic`.
- Multi-file / repository review with cross-module context.
- Optional parallel LangGraph execution mode for high-throughput cloud LLM backends.
- Configurable Ruff/Bandit rule profiles and custom project policy files.
- Optional `.env` auto-loading and persistent report history.
- Formal scoring rubric (only if explicitly defined and validated).
- End-to-end live benchmark suite measuring chosen local/cloud models against labeled Python bug/security datasets.
=======
# Code_Review_Agent
>>>>>>> origin/main

==================================================================================================
## Docker Deployment (Windows + Local Ollama)

The AI Code Review Agent can also run inside a Docker container while using Ollama running natively on the Windows host. This separates the application environment from the local LLM runtime.

### Architecture

```text
Windows Host
│
├── Ollama
│   └── qwen2.5-coder:7b
│       └── localhost:11434
│
└── Docker Desktop (WSL 2)
    │
    └── AI Code Review Agent
        ├── Python 3.13
        ├── Streamlit
        ├── LangGraph
        ├── Ruff
        └── Bandit
            │
            └── host.docker.internal:11434
                └── Windows Ollama API
```

### Prerequisites

- Windows with Docker Desktop installed and running.
- Docker Desktop configured with the WSL 2 backend.
- Ollama installed on Windows.
- A locally downloaded Ollama model.
- Git and PowerShell.

### 1. Prepare Ollama

Install Ollama from https://ollama.com/download.

Download the recommended coding model:

```powershell
ollama pull qwen2.5-coder:7b
```

Verify the installed model:

```powershell
ollama list
```

Ensure the Ollama service is running and accessible at:

```text
http://localhost:11434
```

### 2. Build the Docker image

Navigate to the project directory:

```powershell
cd AI_Code_Review_Agent
```

Build the application image:

```powershell
docker compose build
```

This installs the Python dependencies and packages the application into a Docker image. Ollama and its models are not included in the image.

### 3. Start the application

Start the container in detached mode:

```powershell
docker compose up -d
```

Verify the running container:

```powershell
docker ps
```

### 4. Access the Streamlit application

Open the following URL in your browser:

```text
http://localhost:8501
```

The application connects to Windows-hosted Ollama using:

```text
http://host.docker.internal:11434
```

This hostname allows the Docker container to communicate with services running on the Windows host.

### 5. Docker configuration

The deployment uses three configuration files:

| File | Responsibility |
|---|---|
| `Dockerfile` | Defines the Python 3.13 application image and Streamlit startup command. |
| `.dockerignore` | Excludes virtual environments, Git history, caches, and environment secrets from the build context. |
| `docker-compose.yml` | Configures the application container, port mapping, Ollama endpoint, and environment variables. |

The Compose configuration uses:

```yaml
environment:
  OLLAMA_HOST: "http://host.docker.internal:11434"
  CODE_REVIEW_LLM_PROVIDER: "ollama"
  CODE_REVIEW_ENABLE_LLM: "true"
  CODE_REVIEW_STATIC_ONLY_FALLBACK: "true"
  CODE_REVIEW_OLLAMA_MODEL: "qwen2.5-coder:7b"
```

### 6. Verify Docker-to-Ollama connectivity

Execute the following command from PowerShell:

```powershell
docker compose exec code-review-agent python -c "import urllib.request; print(urllib.request.urlopen('http://host.docker.internal:11434/api/tags', timeout=10).read().decode())"
```

The response should contain the installed Ollama model information.

### 7. Container security configuration

The initial Docker deployment includes the following security measures:

- Runs the application as a non-root Linux user (`appuser`).
- Does not use privileged container mode.
- Binds Streamlit to `127.0.0.1:8501`, restricting access to the local Windows machine.
- Excludes `.env` files, virtual environments, Git history, and cache directories from the Docker build context.
- Keeps Ollama and its model files outside the application image.
- Does not mount the Docker socket into the application container.

These measures provide a baseline for isolated local development. They do not constitute a complete security boundary.

### 8. Useful Docker commands

Check running containers:

```powershell
docker ps
```

View application logs:

```powershell
docker compose logs -f
```

Stop the application:

```powershell
docker compose down
```

Restart the application:

```powershell
docker compose up -d
```

Rebuild after application or dependency changes:

```powershell
docker compose up -d --build
```

### Deployment Notes

- Docker packages the application and its dependencies; it does not package the Ollama model.
- Local LLM inference is handled by Ollama on the Windows host.
- The application can operate in static-only fallback mode if the LLM provider is unavailable and fallback is enabled.
- The Docker deployment does not change the application's existing code-analysis and evidence-verification workflow.
- The local deployment is intended for controlled development and experimentation.

---
