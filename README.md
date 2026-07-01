# Ambient Expense Audit & Approval System

This repository contains a comprehensive **Enterprise-grade ReAct Expense Audit and Approval System**. It is built on Google's **Agent Development Kit (ADK)** and leverages Gemini models via Vertex AI. 

The system provides a **Dual-Strategy Automation Workflow** that dynamically audits employee expenses for policy violations, potential prompt injection, and PII leaks, before routing them to automated approvals or holding them for human review via an interactive manager dashboard.

---

## 🏗️ System Architecture

The system utilizes an event-driven microservice architecture with two primary components:
1. **Agent Backend (ADK / Agent Runtime):** A stateful ReAct agent executing a custom multi-node workflow that acts as a secure firewall, compliance checker, and autonomous decision-maker.
2. **Management Dashboard (FastAPI / Frontend):** A modern FastAPI application serving a responsive HTML5 dashboard. It interacts with the Vertex AI Session Service to pull pending reviews, display real-time telemetry, and send human approval/rejection decisions back to resume paused agent sessions.

### Architecture Data Flow Diagram

```mermaid
graph TD
    %% Define components
    subgraph Client Space
        Emp[Employee / Source Payload]
        Mgr[Manager / Compliance Officer]
    end

    subgraph Frontend Microservice [FastAPI Manager Dashboard]
        FE_Route["/ (Dashboard GUI)"]
        API_Pending["/api/pending"]
        API_Action["/api/approve | /api/reject"]
    end

    subgraph Backend Agent Platform [ADK ReAct Agent Workflow]
        InputNode[extract_expense]
        SecCheck[security_checkpoint]
        RouterNode[route_expense]
        AutoAppNode[auto_approve]
        ReviewNode[manual_review]
        LlmReview[LLM Risk Assessment]
    end

    subgraph GCP Infrastructure
        VASS[(Vertex AI Session Service)]
        GCS[(GCS Bucket: /completions)]
        BQ[(BigQuery Telemetry)]
    end

    %% Event Flows
    Emp -->|Raw JSON / PubSub| InputNode
    InputNode -->|1. Redact PII & Filter Injection| SecCheck
    
    %% Security results
    SecCheck -->|Injection Detected| ReviewNode
    SecCheck -->|Clean| RouterNode
    
    %% Routing results
    RouterNode -->|< $100| AutoAppNode
    RouterNode -->|>= $100| LlmReview
    LlmReview --> ReviewNode
    
    %% Session Suspension & HIIP
    ReviewNode -->|Interrupt: adk_request_input| VASS
    
    %% Dashboard Interaction
    Mgr -->|View dashboard| FE_Route
    FE_Route -->|Query pending reviews| API_Pending
    API_Pending <-->|Scan paused sessions| VASS
    
    %% Interactive resume
    Mgr -->|Approve/Reject| API_Action
    API_Action -->|Submit function response| VASS
    VASS -->|Resume Agent| InputNode
    
    %% Direct Telemetry
    BackendAgentPlatform -.->|Direct OTel Upload| GCS
    BackendAgentPlatform -.->|Stdout Sinks| BQ
```

---

## 📂 Repository Folder Structure

```
ambient-expense-approval-system/
├── README.md                 # Root documentation, architecture, and setup guide
├── .gitignore                # Standard excludes (venv, .env, caches)
│
├── frontend/                 # FastAPI Dashboard Web Service
│   ├── main.py               # Main application and interactive UI routes
│   ├── requirements.txt      # Python package dependencies
│   ├── pyproject.toml        # Frontend project metadata
│   └── Dockerfile            # Container definition for dashboard deployment
│
└── backend/                  # Google ADK Expense Agent
    ├── pyproject.toml        # Backend package dependencies
    ├── uv.lock               # Deterministic dependency lockfile
    ├── expense_agent/        # Core agent package
    │   ├── __init__.py
    │   ├── agent.py          # Main ReAct agent workflow and node logic
    │   ├── agent_runtime_app.py # Reasoning Engine entrypoint definition
    │   ├── config.py         # Local threshold and service configurations
    │   └── app_utils/        # Supporting utilities
    │       ├── fast_api_app.py # Local debugging API server
    │       ├── telemetry.py  # OpenTelemetry instrumentation initialization
    │       └── typing.py     # Custom telemetry type structures
    │
    └── tests/                # Test suites & evaluation framework
        ├── unit/             # Code correctness test files
        ├── integration/      # Local multi-node test scenarios
        └── eval/             # systematic quality evaluations
            ├── eval_config.yaml # Metrics definitions (Completeness, Safety)
            ├── generate_traces.py # Local trace generator script
            └── datasets/     # Structured evaluation scenarios
                └── basic-dataset.json
```

---

## 🛡️ Key Features & Implementation Details

### 1. Multi-Stage Security Firewall
Before any data reaches the Large Language Model (LLM), the agent sanitizes the input payload in the `security_checkpoint` node:
* **PII Redaction:** Surgically scrubs Social Security Numbers (SSNs) and Credit Card numbers from expense descriptions using regex filters to avoid compliance leaks.
* **Prompt Injection Defender:** Scans descriptions against known hostile system override patterns (e.g., *"ignore previous instructions"*). If an injection attempt is detected, the agent bypasses the LLM reviewer entirely, sets a risk score of `10`, and routes the payload directly to a high-severity alert pool.

### 2. Dual-Strategy Context Parsing
When managers use the frontend dashboard, it dynamically retrieves active sessions. To display rich details, the dashboard implements a dual-strategy:
* **Regex Prompt Parser:** Fallback parsing of standardized text prompt patterns if state variables are unpopulated.
* **Direct Session State Extraction:** Direct parsing of structured JSON state variables (`expense`, `risk_assessment`) serialized natively in the Vertex AI Session Service.

### 3. OpenTelemetry GenAI Logging Flow
Unlike standard Cloud Logging exports, the agent leverages specialized **OpenTelemetry GenAI Instrumentation** to stream detailed, structured execution summaries directly to Cloud Storage:
* The application utilizes the OpenTelemetry hooks to intercept model invocations and saves them directly as `jsonl` logs inside `gs://{bucket_name}/completions` in real-time.
* This direct transfer is initiated by the application container itself, bypassing slow log parsing and ensuring instantaneous synchronization with Cloud Storage.

---

## 🚀 Setup & Execution Instructions

### Prerequisites
* Python 3.11+
* `uv` (Fastest Python package manager, recommended): [Install Guide](https://docs.astral.sh/uv/)
* Google Cloud SDK (`gcloud` CLI): [Install Guide](https://cloud.google.com/sdk/docs/install)
* Git

---

### 1. Backend Agent Configuration

1. Navigate to the backend directory:
   ```bash
   cd backend
   ```

2. Synchronize virtual environment and install all dependencies:
   ```bash
   uv sync
   ```

3. Authenticate with Google Cloud Services:
   ```bash
   gcloud auth login
   gcloud auth application-default login
   ```

4. Create a `.env` file in the `backend/` directory with your Google Cloud details:
   ```env
   GOOGLE_CLOUD_PROJECT=your-gcp-project-id
   GOOGLE_CLOUD_LOCATION=us-east1
   ```

5. Run unit and integration tests locally to verify correctness:
   ```bash
   uv run pytest tests/unit tests/integration
   ```

6. Deploy the agent backend to the **Gemini Enterprise Agent Platform** (Reasoning Engine):
   ```bash
   uv run google-agents-cli deploy
   ```
   *Note: After successful deployment, copy the generated `agent_runtime_id` from the output or from `deployment_metadata.json`.*

---

### 2. Frontend Dashboard Configuration

1. Navigate to the frontend directory:
   ```bash
   cd ../frontend
   ```

2. Configure environment variables for the frontend. Create a `.env` file inside the `frontend/` directory:
   ```env
   GOOGLE_CLOUD_PROJECT=your-gcp-project-id
   GOOGLE_CLOUD_LOCATION=us-east1
   AGENT_RUNTIME_ID=your-copied-agent-runtime-id
   ```

3. Install frontend dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Run the interactive dashboard web server locally:
   ```bash
   uvicorn main:app --reload --port 8080
   ```

5. Access the dashboard in your browser at `http://localhost:8080`.

---

## 📊 Evaluation & Validation

To systematically evaluate the quality and safety of the ReAct agent's decision-making, we use the `google-agents-cli` evaluation framework:

1. **Synthesize baseline evaluations:**
   ```bash
   cd backend
   uv run google-agents-cli eval dataset synthesize
   ```

2. **Generate evaluation traces** (runs the agent over your datasets and records execution paths):
   ```bash
   uv run google-agents-cli eval generate
   ```

3. **Grade the traces** against the compliance and quality rules defined in `eval_config.yaml`:
   ```bash
   uv run google-agents-cli eval grade
   ```

This eval-fix loop acts as our quality validation process, ensuring the agent remains secure, highly accurate, and compliant prior to code check-ins.
