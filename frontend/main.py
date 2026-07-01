import os
import sys
import re
import asyncio
from typing import Any
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel
from dotenv import load_dotenv

# Resolve parent environment and paths dynamically (supporting local dev structure)
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_backend_dir = os.path.abspath(os.path.join(current_dir, "..", "backend"))

if os.path.exists(parent_backend_dir):
    sys.path.append(parent_backend_dir)
    # Check for local virtual environment site-packages if running locally
    for venv_name in [".venv", "venv"]:
        venv_site = os.path.join(parent_backend_dir, venv_name, "Lib", "site-packages")
        if os.path.exists(venv_site):
            sys.path.insert(0, venv_site)
            break

# Load environment variables
load_dotenv()
if os.path.exists(parent_backend_dir):
    parent_env = os.path.join(parent_backend_dir, ".env")
    if os.path.exists(parent_env):
        load_dotenv(parent_env)

import google.auth
from google.auth.exceptions import DefaultCredentialsError

# Setup default GCP project/location/runner if not in env
try:
    _, auth_project = google.auth.default()
except DefaultCredentialsError:
    auth_project = "grand-store-500412-f8"

PROJECT_ID = os.environ.get("GOOGLE_CLOUD_PROJECT") or os.environ.get("GOOGLE_PROJECT") or auth_project
LOCATION = os.environ.get("GOOGLE_CLOUD_LOCATION", "us-east1")
AGENT_RUNTIME_ID = os.environ.get("AGENT_RUNTIME_ID") or "2216158044759261184"

# Set them back into the environment to make sure SDK reads them properly
os.environ["GOOGLE_CLOUD_PROJECT"] = PROJECT_ID
os.environ["GOOGLE_CLOUD_LOCATION"] = LOCATION
os.environ["AGENT_RUNTIME_ID"] = AGENT_RUNTIME_ID

print("==============================================================================")
print("MANAGER DASHBOARD MICROSERVICE STARTING UP")
print(f"GCP Project:        {PROJECT_ID}")
print(f"GCP Location:       {LOCATION}")
print(f"Agent Runtime ID:   {AGENT_RUNTIME_ID}")
print("==============================================================================")

from google.adk.sessions.vertex_ai_session_service import VertexAiSessionService
import vertexai
from vertexai.preview import reasoning_engines

app = FastAPI(title="Manager Expense Approval Dashboard")

# ------------------------------------------------------------------------------
# DUAL-STRATEGY EXTRACTION HELPER: REGEX PROMPT PARSER
# ------------------------------------------------------------------------------
def parse_prompt_message(message_str: str) -> dict:
    """Parses the formatted compliance audit prompt into a structured dictionary."""
    details = {
        "submitter": "Unknown Submitter",
        "amount": 0.0,
        "category": "General",
        "description": "No description available",
        "date": "Unknown Date",
        "risk_score": 1,
        "risk_factors": [],
        "explanation": "No audit summary provided."
    }
    if not message_str:
        return details

    # Parse standard fields using regular expressions
    submitter_match = re.search(r"Submitter:\s*(.*)", message_str)
    if submitter_match:
        details["submitter"] = submitter_match.group(1).strip()
        
    amount_match = re.search(r"Amount:\s*\$(.*)", message_str)
    if amount_match:
        try:
            details["amount"] = float(amount_match.group(1).strip().replace(",", ""))
        except Exception:
            pass
            
    category_match = re.search(r"Category:\s*(.*)", message_str)
    if category_match:
        details["category"] = category_match.group(1).strip()
        
    description_match = re.search(r"Description:\s*(.*)", message_str)
    if description_match:
        details["description"] = description_match.group(1).strip()
        
    date_match = re.search(r"Date:\s*(.*)", message_str)
    if date_match:
        details["date"] = date_match.group(1).strip()
        
    risk_score_match = re.search(r"Risk Score:\s*(\d+)/10", message_str)
    if risk_score_match:
        try:
            details["risk_score"] = int(risk_score_match.group(1).strip())
        except Exception:
            pass
        
    risk_factors_match = re.search(r"Risk Factors:\s*(.*)", message_str)
    if risk_factors_match:
        factors_str = risk_factors_match.group(1).strip()
        if factors_str and factors_str.lower() != "none":
            details["risk_factors"] = [f.strip() for f in factors_str.split(",")]
            
    explanation_match = re.search(r"Explanation:\s*(.*)", message_str)
    if explanation_match:
        details["explanation"] = explanation_match.group(1).strip()
        
    return details


# ------------------------------------------------------------------------------
# ENDPOINT: GET /api/pending
# ------------------------------------------------------------------------------
@app.get("/api/pending")
async def get_pending_approvals():
    """Concurrently queries all sessions and extracts those waiting on approval."""
    try:
        session_service = VertexAiSessionService(
            project=PROJECT_ID,
            location=LOCATION,
            agent_engine_id=AGENT_RUNTIME_ID
        )
        
        # List all sessions (no user_id filter is passed to list everything)
        resp = await session_service.list_sessions(app_name="expense_agent")
        sessions = getattr(resp, "sessions", [])
        
        async def check_session(s) -> Any:
            try:
                full_sess = await session_service.get_session(
                    app_name="expense_agent",
                    user_id=s.user_id,
                    session_id=s.id
                )
                if not full_sess or not full_sess.events:
                    return None
                
                # Identify chronologically unique invocation IDs in the session
                invocation_ids = []
                for event in full_sess.events:
                    inv_id = getattr(event, "invocation_id", None) or getattr(event, "invocationId", None)
                    if inv_id and inv_id not in invocation_ids:
                        invocation_ids.append(inv_id)
                
                if not invocation_ids:
                    return None
                
                # We only check the status of the last invocation ID of a session
                last_invoc_id = invocation_ids[-1]
                
                last_events = [
                    e for e in full_sess.events
                    if (getattr(e, "invocation_id", None) or getattr(e, "invocationId", None)) == last_invoc_id
                ]
                
                calls = {}
                # Search for adk_request_input function calls within the last invocation's events
                for event in last_events:
                    for fc in event.get_function_calls():
                        if fc.name == "adk_request_input":
                            calls[fc.id] = fc
                
                # If the last invocation does not contain any adk_request_input calls, it is not pending review
                if not calls:
                    return None
                
                # Check for any function response to these calls in ALL events of the session
                responses = {}
                for event in full_sess.events:
                    for fr in event.get_function_responses():
                        if fr.name == "adk_request_input":
                            responses[fr.id] = fr
                
                # Filter out calls that have already been responded to
                pending_calls = {}
                for cid, fc in calls.items():
                    if cid not in responses:
                        pending_calls[cid] = fc
                
                if not pending_calls:
                    return None
                
                interrupt_id = list(pending_calls.keys())[0]
                fc = pending_calls[interrupt_id]
                prompt_msg = fc.args.get("message", "")
                # 1. Start with the regex-extracted details
                details = parse_prompt_message(prompt_msg)
                
                # 2. Dual-Strategy: Override with actual session state if available
                sess_state = getattr(full_sess, "state", {})
                if isinstance(sess_state, dict):
                    expense_state = sess_state.get("expense")
                    risk_state = sess_state.get("risk_assessment")
                    if expense_state:
                        details["submitter"] = expense_state.get("submitter", details["submitter"])
                        try:
                            details["amount"] = float(expense_state.get("amount", details["amount"]))
                        except Exception:
                            pass
                        details["category"] = expense_state.get("category", details["category"])
                        details["description"] = expense_state.get("description", details["description"])
                        details["date"] = expense_state.get("date", details["date"])
                    if risk_state:
                        try:
                            details["risk_score"] = int(risk_state.get("risk_score", details["risk_score"]))
                        except Exception:
                            pass
                        details["risk_factors"] = risk_state.get("risk_factors", details["risk_factors"])
                        details["explanation"] = risk_state.get("explanation", details["explanation"])
                
                return {
                    "session_id": str(s.id),
                    "interrupt_id": interrupt_id,
                    "user_id": s.user_id,
                    "expense": {
                        "submitter": details["submitter"],
                        "amount": details["amount"],
                        "category": details["category"],
                        "description": details["description"],
                        "date": details["date"]
                    },
                    "risk_assessment": {
                        "risk_score": details["risk_score"],
                        "risk_factors": details["risk_factors"],
                        "explanation": details["explanation"]
                    }
                }
            except Exception as e:
                print(f"Error reading session {s.id}: {e}")
            return None

        # Execute session history queries concurrently for maximal performance
        tasks = [check_session(s) for s in sessions]
        results = await asyncio.gather(*tasks)
        
        # Filter out None and return
        pending_list = [r for r in results if r is not None]
        return pending_list

    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


# ------------------------------------------------------------------------------
# ENDPOINT: POST /api/action/{session_id}
# ------------------------------------------------------------------------------
class ActionRequest(BaseModel):
    approved: bool
    interrupt_id: str
    user_id: str = "default-user"

@app.post("/api/action/{session_id}")
async def take_manager_action(session_id: str, payload: ActionRequest):
    """Resumes the paused session on remote Agent Runtime."""
    try:
        vertexai.init(project=PROJECT_ID, location=LOCATION)
        
        engine_path = f"projects/{PROJECT_ID}/locations/{LOCATION}/reasoningEngines/{AGENT_RUNTIME_ID}"
        remote_app = reasoning_engines.ReasoningEngine(engine_path)
        
        # Bypasses the SDK bug by manually wrapping and binding stream_query onto ReasoningEngine
        from vertexai.reasoning_engines._reasoning_engines import _wrap_stream_query_operation
        import types
        
        stream_query_method = _wrap_stream_query_operation(
            method_name="stream_query",
            doc="Streams queries from reasoning engine"
        )
        remote_app.stream_query = types.MethodType(stream_query_method, remote_app)
        
        # Format the resume payload precisely as requested by the user
        resume_payload = {
            "role": "user",
            "parts": [
                {
                    "function_response": {
                        "id": payload.interrupt_id,
                        "name": "adk_request_input",
                        "response": {
                            "approved": payload.approved,
                            # Also include decision as string to satisfy the agent's internal routing
                            "decision": "APPROVED" if payload.approved else "REJECTED"
                        }
                    }
                }
            ]
        }
        
        # Invoke stream_query strictly with the actual session user_id to avoid ownership mismatch errors
        print(f"Resuming session {session_id} for user {payload.user_id} on Agent Runtime...")
        stream = remote_app.stream_query(
            user_id=payload.user_id,
            session_id=session_id,
            message=resume_payload
        )
        
        # Consume the generator stream to enforce completion on the GCP agent runner
        chunks = []
        for chunk in stream:
            chunks.append(chunk)
            print("Stream progress chunk:", chunk)
            
        return {"status": "success", "session_id": session_id, "chunks": chunks}
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


# ------------------------------------------------------------------------------
# ENDPOINT: POST /api/ingest (PUBSUB EVENT INGESTION GATEWAY)
# ------------------------------------------------------------------------------
from fastapi import BackgroundTasks
import base64
import json

async def run_reasoning_engine_workflow(user_id: str, message_payload: Any):
    print(f"--- [Background Execution START] | User ID: {user_id} ---")
    try:
        vertexai.init(project=PROJECT_ID, location=LOCATION)
        engine_path = f"projects/{PROJECT_ID}/locations/{LOCATION}/reasoningEngines/{AGENT_RUNTIME_ID}"
        remote_app = reasoning_engines.ReasoningEngine(engine_path)
        
        from vertexai.reasoning_engines._reasoning_engines import _wrap_stream_query_operation
        import types
        stream_query_method = _wrap_stream_query_operation(
            method_name="stream_query",
            doc="Streams queries from reasoning engine"
        )
        remote_app.stream_query = types.MethodType(stream_query_method, remote_app)
        
        # Build the message string or dictionary to pass to stream_query
        if isinstance(message_payload, dict):
            query_val = json.dumps(message_payload)
        else:
            query_val = str(message_payload)
            
        print(f"Calling stream_query with: {query_val[:300]}")
        stream = remote_app.stream_query(
            user_id=user_id,
            message=query_val
        )
        
        # Consume the generator stream to enforce completion on GCP agent runner
        chunks = []
        for chunk in stream:
            chunks.append(chunk)
            try:
                print("Stream chunk:", chunk)
            except Exception:
                print("Stream chunk (not printable due to encoding):", type(chunk))
            
        print(f"--- [Background Execution SUCCESS] completed. ---")
    except Exception as e:
        import traceback
        print(f"--- [Background Execution ERROR] failed: {e} ---")
        traceback.print_exc()

@app.post("/api/ingest")
async def ingest_pubsub_event(payload: dict[str, Any], background_tasks: BackgroundTasks):
    """Securely receives Pub/Sub trigger events, acknowledges them instantly to prevent timeouts,
    and delegates reasoning engine execution to a background task thread.
    """
    print(f"========================================= INCOMING PUBSUB PAYLOAD =========================================")
    print(json.dumps(payload, indent=2))
    print(f"==========================================================================================================")
    
    # Extract message data. Handle standard wrapped format first.
    message_wrapper = payload.get("message")
    raw_data = None
    
    if isinstance(message_wrapper, dict) and "data" in message_wrapper:
        # Standard wrapped format
        try:
            encoded_data = message_wrapper["data"]
            decoded_bytes = base64.b64decode(encoded_data)
            raw_data = json.loads(decoded_bytes.decode("utf-8"))
            print("Successfully decoded wrapped Pub/Sub message data.")
        except Exception as e:
            print(f"Failed to decode wrapped Pub/Sub data: {e}")
            try:
                raw_data = decoded_bytes.decode("utf-8")
            except Exception:
                raw_data = message_wrapper["data"]
    else:
        # Unwrapped format or custom raw test payload
        raw_data = payload
        print("Using payload directly (unwrapped or direct test JSON).")
        
    # Now extract user_id and actual query/message from raw_data
    user_id = "test-user-1" # Safe default
    actual_message_payload = raw_data
    
    if isinstance(raw_data, dict):
        input_data = raw_data.get("input")
        if isinstance(input_data, dict):
            user_id = input_data.get("user_id") or input_data.get("userId") or user_id
            inner_msg = input_data.get("message") or input_data.get("input")
            if inner_msg:
                if isinstance(inner_msg, str):
                    try:
                        actual_message_payload = json.loads(inner_msg)
                        print("Decoded inner message JSON string.")
                    except Exception:
                        actual_message_payload = inner_msg
                else:
                    actual_message_payload = inner_msg
        else:
            user_id = raw_data.get("user_id") or raw_data.get("userId") or user_id
            
    if isinstance(actual_message_payload, dict):
        actual_message_payload["user_id"] = user_id

    print(f"Routing to background workflow task: user_id='{user_id}'")
    print(f"Parsed final message payload: {actual_message_payload}")
    
    # Queue the heavy Reasoning Engine invocation to run asynchronously in the background
    background_tasks.add_task(run_reasoning_engine_workflow, user_id, actual_message_payload)
    
    # Instantly return HTTP 200 OK to Pub/Sub to ACK the message and avoid any retry loops or timeouts!
    return JSONResponse(status_code=200, content={"status": "acknowledged", "user_id": user_id})


# ------------------------------------------------------------------------------
# ENDPOINT: GET / (PREMIUM GLASSMORPHIC USER INTERFACE)
# ------------------------------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
async def get_dashboard():
    """Serves the elite manager dashboard with modern visual aesthetics."""
    html_content = """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Expense Audit Dashboard</title>
        <!-- Modern Premium Typography -->
        <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Outfit:wght@400;500;600;700;800&display=swap" rel="stylesheet">
        <style>
            :root {
                --primary: #3b82f6;
                --primary-glow: rgba(59, 130, 246, 0.4);
                --success: #10b981;
                --success-glow: rgba(16, 185, 129, 0.4);
                --danger: #ef4444;
                --danger-glow: rgba(239, 68, 68, 0.4);
                --warning: #f59e0b;
                --bg: #07070a;
                --card-bg: rgba(20, 20, 28, 0.45);
                --border: rgba(255, 255, 255, 0.08);
                --text: #f3f4f6;
                --text-muted: #9ca3af;
            }

            * {
                box-sizing: border-box;
                margin: 0;
                padding: 0;
            }

            body {
                font-family: 'Inter', sans-serif;
                background-color: var(--bg);
                color: var(--text);
                min-height: 100vh;
                overflow-x: hidden;
                position: relative;
            }

            /* Sleek Glowing Background Ambient Effects */
            .bg-glow-1 {
                position: fixed;
                top: -10%;
                left: -10%;
                width: 50%;
                height: 50%;
                border-radius: 50%;
                background: radial-gradient(circle, rgba(59, 130, 246, 0.08) 0%, transparent 70%);
                pointer-events: none;
                z-index: 0;
                animation: float-glow-1 20s infinite alternate ease-in-out;
            }

            .bg-glow-2 {
                position: fixed;
                bottom: -10%;
                right: -10%;
                width: 60%;
                height: 60%;
                border-radius: 50%;
                background: radial-gradient(circle, rgba(16, 185, 129, 0.06) 0%, transparent 70%);
                pointer-events: none;
                z-index: 0;
                animation: float-glow-2 25s infinite alternate ease-in-out;
            }

            @keyframes float-glow-1 {
                0% { transform: translate(0, 0) scale(1); }
                100% { transform: translate(5%, 5%) scale(1.1); }
            }
            @keyframes float-glow-2 {
                0% { transform: translate(0, 0) scale(1); }
                100% { transform: translate(-5%, -5%) scale(1.15); }
            }

            /* Container & Header */
            .container {
                max-width: 1300px;
                margin: 0 auto;
                padding: 40px 20px;
                position: relative;
                z-index: 1;
            }

            header {
                display: flex;
                justify-content: space-between;
                align-items: center;
                margin-bottom: 50px;
                border-bottom: 1px solid var(--border);
                padding-bottom: 25px;
            }

            .logo-section h1 {
                font-family: 'Outfit', sans-serif;
                font-size: 2.2rem;
                font-weight: 800;
                letter-spacing: -0.5px;
                background: linear-gradient(135deg, #ffffff 40%, #a5b4fc 100%);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
            }

            .logo-section p {
                font-size: 0.95rem;
                color: var(--text-muted);
                margin-top: 5px;
            }

            .status-badge {
                display: flex;
                align-items: center;
                gap: 8px;
                background-color: rgba(59, 130, 246, 0.1);
                border: 1px solid rgba(59, 130, 246, 0.2);
                padding: 10px 18px;
                border-radius: 30px;
                font-size: 0.85rem;
                font-weight: 600;
                color: #60a5fa;
                box-shadow: 0 0 15px rgba(59, 130, 246, 0.1);
            }

            .status-dot {
                width: 8px;
                height: 8px;
                background-color: #3b82f6;
                border-radius: 50%;
                box-shadow: 0 0 10px #3b82f6;
                animation: pulse 2s infinite;
            }

            @keyframes pulse {
                0% { transform: scale(0.95); opacity: 0.5; }
                50% { transform: scale(1.2); opacity: 1; }
                100% { transform: scale(0.95); opacity: 0.5; }
            }

            /* Grid of Cards */
            .grid {
                display: grid;
                grid-template-columns: repeat(auto-fill, minmax(380px, 1fr));
                gap: 25px;
            }

            /* Card Glassmorphic Design */
            .card {
                background: var(--card-bg);
                backdrop-filter: blur(14px);
                -webkit-backdrop-filter: blur(14px);
                border: 1px solid var(--border);
                border-radius: 20px;
                padding: 24px;
                display: flex;
                flex-direction: column;
                justify-content: space-between;
                position: relative;
                overflow: hidden;
                transition: all 0.4s cubic-bezier(0.16, 1, 0.3, 1);
            }

            .card:hover {
                transform: translateY(-8px);
                border-color: rgba(255, 255, 255, 0.18);
                box-shadow: 0 15px 35px rgba(0, 0, 0, 0.4), 
                            0 0 25px rgba(255, 255, 255, 0.02);
            }

            /* Card Glows depending on risk */
            .card.risk-high {
                background: linear-gradient(135deg, rgba(20, 20, 28, 0.5) 0%, rgba(239, 68, 68, 0.02) 100%);
            }
            .card.risk-high::before {
                content: '';
                position: absolute;
                top: 0;
                left: 0;
                width: 100%;
                height: 3px;
                background: linear-gradient(90deg, var(--danger) 0%, transparent 100%);
            }

            .card.risk-med::before {
                content: '';
                position: absolute;
                top: 0;
                left: 0;
                width: 100%;
                height: 3px;
                background: linear-gradient(90deg, var(--warning) 0%, transparent 100%);
            }

            .card.risk-low::before {
                content: '';
                position: absolute;
                top: 0;
                left: 0;
                width: 100%;
                height: 3px;
                background: linear-gradient(90deg, var(--success) 0%, transparent 100%);
            }

            .card-header {
                display: flex;
                justify-content: space-between;
                align-items: flex-start;
                margin-bottom: 20px;
            }

            .submitter-info {
                display: flex;
                flex-direction: column;
            }

            .submitter-info .name {
                font-family: 'Outfit', sans-serif;
                font-weight: 600;
                font-size: 1.15rem;
                letter-spacing: -0.2px;
            }

            .submitter-info .user-id {
                font-size: 0.8rem;
                color: #60a5fa;
                font-weight: 500;
                margin-top: 3px;
            }

            .submitter-info .date {
                font-size: 0.8rem;
                color: var(--text-muted);
                margin-top: 3px;
            }

            .amount-tag {
                font-family: 'Outfit', sans-serif;
                font-size: 1.4rem;
                font-weight: 700;
                color: #ffffff;
                text-shadow: 0 0 10px rgba(255, 255, 255, 0.1);
            }

            .card-body {
                margin-bottom: 24px;
            }

            .category-badge {
                display: inline-block;
                padding: 4px 10px;
                border-radius: 6px;
                font-size: 0.75rem;
                font-weight: 600;
                text-transform: uppercase;
                letter-spacing: 0.5px;
                background-color: rgba(255, 255, 255, 0.06);
                border: 1px solid var(--border);
                color: var(--text-muted);
                margin-bottom: 15px;
            }

            .card-desc {
                font-size: 0.9rem;
                line-height: 1.5;
                color: #d1d5db;
                display: -webkit-box;
                -webkit-line-clamp: 2;
                -webkit-box-orient: vertical;
                overflow: hidden;
                margin-bottom: 20px;
            }

            /* Micro Risk Bar */
            .risk-indicator-row {
                display: flex;
                align-items: center;
                justify-content: space-between;
                background: rgba(0, 0, 0, 0.2);
                border-radius: 12px;
                padding: 10px 14px;
                border: 1px solid rgba(255, 255, 255, 0.03);
            }

            .risk-text-side {
                display: flex;
                flex-direction: column;
            }

            .risk-label {
                font-size: 0.75rem;
                text-transform: uppercase;
                letter-spacing: 0.5px;
                color: var(--text-muted);
            }

            .risk-value-text {
                font-family: 'Outfit', sans-serif;
                font-weight: 700;
                font-size: 1rem;
                margin-top: 2px;
            }

            .card.risk-high .risk-value-text { color: var(--danger); }
            .card.risk-med .risk-value-text { color: var(--warning); }
            .card.risk-low .risk-value-text { color: var(--success); }

            .risk-score-dot-bar {
                display: flex;
                gap: 4px;
            }

            .risk-dot {
                width: 6px;
                height: 6px;
                border-radius: 50%;
                background-color: rgba(255, 255, 255, 0.1);
            }

            /* High risk dots */
            .card.risk-high .risk-dot-filled { background-color: var(--danger); box-shadow: 0 0 6px var(--danger); }
            .card.risk-med .risk-dot-filled { background-color: var(--warning); box-shadow: 0 0 6px var(--warning); }
            .card.risk-low .risk-dot-filled { background-color: var(--success); box-shadow: 0 0 6px var(--success); }

            /* Card Actions */
            .card-actions {
                display: grid;
                grid-template-columns: 1fr auto;
                gap: 12px;
                margin-top: auto;
            }

            .btn {
                font-family: 'Inter', sans-serif;
                font-size: 0.85rem;
                font-weight: 600;
                padding: 12px 18px;
                border-radius: 12px;
                cursor: pointer;
                border: 1px solid transparent;
                transition: all 0.3s cubic-bezier(0.16, 1, 0.3, 1);
                display: flex;
                align-items: center;
                justify-content: center;
                gap: 8px;
            }

            .btn-primary {
                background: linear-gradient(135deg, rgba(255, 255, 255, 0.08) 0%, rgba(255, 255, 255, 0.03) 100%);
                color: #ffffff;
                border-color: var(--border);
            }

            .btn-primary:hover {
                background: linear-gradient(135deg, rgba(255, 255, 255, 0.15) 0%, rgba(255, 255, 255, 0.05) 100%);
                border-color: rgba(255, 255, 255, 0.2);
            }

            .btn-action {
                border-radius: 12px;
                width: 44px;
                height: 44px;
                padding: 0;
            }

            .btn-approve {
                background: rgba(16, 185, 129, 0.1);
                color: #34d399;
                border-color: rgba(16, 185, 129, 0.15);
            }

            .btn-approve:hover {
                background: var(--success);
                color: #ffffff;
                box-shadow: 0 0 15px var(--success-glow);
                transform: scale(1.05);
            }

            .btn-reject {
                background: rgba(239, 68, 68, 0.1);
                color: #f87171;
                border-color: rgba(239, 68, 68, 0.15);
            }

            .btn-reject:hover {
                background: var(--danger);
                color: #ffffff;
                box-shadow: 0 0 15px var(--danger-glow);
                transform: scale(1.05);
            }

            /* Slide-out Compliance Drawer (Premium Modal) */
            .drawer-overlay {
                position: fixed;
                top: 0;
                left: 0;
                width: 100%;
                height: 100%;
                background-color: rgba(0, 0, 0, 0.6);
                backdrop-filter: blur(8px);
                z-index: 100;
                opacity: 0;
                pointer-events: none;
                transition: opacity 0.4s ease;
            }

            .drawer-overlay.active {
                opacity: 1;
                pointer-events: auto;
            }

            .drawer {
                position: fixed;
                top: 0;
                right: -480px;
                width: 480px;
                height: 100%;
                background: rgba(18, 18, 24, 0.95);
                backdrop-filter: blur(20px);
                -webkit-backdrop-filter: blur(20px);
                border-left: 1px solid var(--border);
                box-shadow: -20px 0 40px rgba(0, 0, 0, 0.5);
                z-index: 101;
                display: flex;
                flex-direction: column;
                transition: right 0.4s cubic-bezier(0.16, 1, 0.3, 1);
                padding: 35px;
            }

            .drawer.active {
                right: 0;
            }

            .drawer-header {
                display: flex;
                justify-content: space-between;
                align-items: center;
                margin-bottom: 30px;
            }

            .drawer-title {
                font-family: 'Outfit', sans-serif;
                font-weight: 700;
                font-size: 1.4rem;
                color: #ffffff;
            }

            .drawer-close {
                background: none;
                border: none;
                color: var(--text-muted);
                cursor: pointer;
                font-size: 1.5rem;
                display: flex;
                align-items: center;
                justify-content: center;
                transition: color 0.3s;
            }

            .drawer-close:hover {
                color: #ffffff;
            }

            .drawer-body {
                flex: 1;
                overflow-y: auto;
                padding-right: 5px;
            }

            /* Custom Scrollbar for Drawer */
            .drawer-body::-webkit-scrollbar {
                width: 6px;
            }
            .drawer-body::-webkit-scrollbar-track {
                background: transparent;
            }
            .drawer-body::-webkit-scrollbar-thumb {
                background: rgba(255, 255, 255, 0.1);
                border-radius: 10px;
            }

            .drawer-section {
                background: rgba(0, 0, 0, 0.2);
                border: 1px solid var(--border);
                border-radius: 16px;
                padding: 20px;
                margin-bottom: 25px;
            }

            .drawer-section-title {
                font-family: 'Outfit', sans-serif;
                font-size: 0.85rem;
                font-weight: 700;
                text-transform: uppercase;
                letter-spacing: 0.8px;
                color: var(--text-muted);
                margin-bottom: 15px;
                display: flex;
                align-items: center;
                gap: 8px;
            }

            .audit-radial-container {
                display: flex;
                align-items: center;
                gap: 20px;
                margin-bottom: 10px;
            }

            .audit-score-ring {
                width: 70px;
                height: 70px;
                border-radius: 50%;
                display: flex;
                align-items: center;
                justify-content: center;
                font-family: 'Outfit', sans-serif;
                font-weight: 800;
                font-size: 1.4rem;
                position: relative;
            }

            .score-high {
                background: radial-gradient(rgba(239, 68, 68, 0.15) 30%, transparent 100%);
                border: 3px solid var(--danger);
                color: var(--danger);
                box-shadow: 0 0 15px rgba(239, 68, 68, 0.2);
            }
            .score-med {
                background: radial-gradient(rgba(245, 158, 11, 0.15) 30%, transparent 100%);
                border: 3px solid var(--warning);
                color: var(--warning);
                box-shadow: 0 0 15px rgba(245, 158, 11, 0.2);
            }
            .score-low {
                background: radial-gradient(rgba(16, 185, 129, 0.15) 30%, transparent 100%);
                border: 3px solid var(--success);
                color: var(--success);
                box-shadow: 0 0 15px rgba(16, 185, 129, 0.2);
            }

            .score-desc-column {
                display: flex;
                flex-direction: column;
                gap: 4px;
            }

            .score-heading {
                font-family: 'Outfit', sans-serif;
                font-weight: 700;
                font-size: 1.1rem;
            }

            .factor-tag-list {
                display: flex;
                flex-direction: column;
                gap: 10px;
            }

            .factor-item {
                display: flex;
                align-items: flex-start;
                gap: 10px;
                font-size: 0.88rem;
                line-height: 1.4;
                color: #e5e7eb;
            }

            .factor-bullet {
                width: 6px;
                height: 6px;
                border-radius: 50%;
                background-color: var(--danger);
                margin-top: 6px;
                flex-shrink: 0;
            }

            .audit-narrative {
                font-size: 0.9rem;
                line-height: 1.6;
                color: #d1d5db;
            }

            /* Bottom sticky actions inside Drawer */
            .drawer-footer {
                display: grid;
                grid-template-columns: 1fr 1fr;
                gap: 15px;
                margin-top: auto;
                padding-top: 25px;
                border-top: 1px solid var(--border);
            }

            .drawer-footer-btn {
                font-family: 'Outfit', sans-serif;
                padding: 14px 20px;
                border-radius: 12px;
                font-size: 0.95rem;
                font-weight: 600;
                cursor: pointer;
                transition: all 0.3s cubic-bezier(0.16, 1, 0.3, 1);
                display: flex;
                align-items: center;
                justify-content: center;
                gap: 10px;
                border: 1px solid transparent;
            }

            .drawer-btn-approve {
                background: linear-gradient(135deg, #10b981 0%, #059669 100%);
                color: white;
                box-shadow: 0 4px 15px rgba(16, 185, 129, 0.25);
            }

            .drawer-btn-approve:hover {
                transform: translateY(-2px);
                box-shadow: 0 6px 20px rgba(16, 185, 129, 0.4);
            }

            .drawer-btn-reject {
                background: linear-gradient(135deg, #ef4444 0%, #dc2626 100%);
                color: white;
                box-shadow: 0 4px 15px rgba(239, 68, 68, 0.25);
            }

            .drawer-btn-reject:hover {
                transform: translateY(-2px);
                box-shadow: 0 6px 20px rgba(239, 68, 68, 0.4);
            }

            /* Loading spinner */
            .spinner {
                width: 18px;
                height: 18px;
                border: 2px solid rgba(255, 255, 255, 0.3);
                border-top-color: #ffffff;
                border-radius: 50%;
                animation: spin 0.8s linear infinite;
            }

            @keyframes spin {
                to { transform: rotate(360deg); }
            }

            /* Loader screen */
            .main-loader {
                display: flex;
                flex-direction: column;
                align-items: center;
                justify-content: center;
                padding: 80px 0;
            }

            .radar-pulse {
                width: 80px;
                height: 80px;
                border-radius: 50%;
                background: radial-gradient(circle, rgba(59, 130, 246, 0.2) 0%, transparent 70%);
                display: flex;
                align-items: center;
                justify-content: center;
                position: relative;
                margin-bottom: 20px;
            }

            .radar-pulse::after {
                content: '';
                position: absolute;
                width: 100%;
                height: 100%;
                border-radius: 50%;
                border: 1px solid rgba(59, 130, 246, 0.3);
                animation: radar 2.5s infinite linear;
            }

            @keyframes radar {
                0% { transform: scale(0.6); opacity: 1; }
                100% { transform: scale(1.8); opacity: 0; }
            }

            .loading-text {
                font-size: 0.95rem;
                color: var(--text-muted);
                letter-spacing: 0.5px;
            }

            /* Empty State */
            .empty-state {
                display: flex;
                flex-direction: column;
                align-items: center;
                justify-content: center;
                padding: 100px 20px;
                text-align: center;
                background: var(--card-bg);
                backdrop-filter: blur(10px);
                border: 1px solid var(--border);
                border-radius: 24px;
                max-width: 600px;
                margin: 40px auto;
            }

            .empty-icon {
                font-size: 3rem;
                margin-bottom: 20px;
                animation: wave 3s infinite alternate ease-in-out;
            }

            @keyframes wave {
                0% { transform: translateY(0) rotate(0); }
                100% { transform: translateY(-5px) rotate(5deg); }
            }

            .empty-state h3 {
                font-family: 'Outfit', sans-serif;
                font-size: 1.4rem;
                font-weight: 700;
                margin-bottom: 10px;
            }

            .empty-state p {
                font-size: 0.92rem;
                color: var(--text-muted);
                line-height: 1.5;
                margin-bottom: 25px;
            }

            /* Toast notifications */
            .toast-container {
                position: fixed;
                bottom: 30px;
                left: 30px;
                z-index: 1000;
                display: flex;
                flex-direction: column;
                gap: 10px;
            }

            .toast {
                background: rgba(18, 18, 24, 0.9);
                backdrop-filter: blur(12px);
                border: 1px solid var(--border);
                padding: 16px 24px;
                border-radius: 12px;
                color: white;
                font-size: 0.9rem;
                font-weight: 500;
                box-shadow: 0 10px 25px rgba(0,0,0,0.3);
                display: flex;
                align-items: center;
                gap: 12px;
                transform: translateX(-120%);
                transition: transform 0.4s cubic-bezier(0.16, 1, 0.3, 1);
            }

            .toast.active {
                transform: translateX(0);
            }

            .toast-success { border-left: 3px solid var(--success); }
            .toast-error { border-left: 3px solid var(--danger); }
        </style>
    </head>
    <body>
        <div class="bg-glow-1"></div>
        <div class="bg-glow-2"></div>

        <div class="container">
            <header>
                <div class="logo-section">
                    <h1>Approval Operations</h1>
                    <p>Compliance Officer Dashboard - Real-Time Agent Control</p>
                </div>
                <div class="status-badge">
                    <div class="status-dot"></div>
                    <span>Remote Agent Runtime Connected</span>
                </div>
            </header>

            <main id="dashboard-main">
                <!-- Loader Screen on Start -->
                <div class="main-loader" id="main-loader">
                    <div class="radar-pulse">
                        <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#3b82f6" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                            <path d="M21 16V8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16z"></path>
                            <polyline points="3.27 6.96 12 12.01 20.73 6.96"></polyline>
                            <line x1="12" y1="22.08" x2="12" y2="12"></line>
                        </svg>
                    </div>
                    <div class="loading-text">Scanning reasoning engine sessions...</div>
                </div>

                <!-- Grid of Cards (Inserted via JS) -->
                <div class="grid" id="pending-grid" style="display: none;"></div>
            </main>
        </div>

        <!-- Compliance Review Slide-out Drawer -->
        <div class="drawer-overlay" id="drawer-overlay" onclick="closeDrawer()"></div>
        <div class="drawer" id="compliance-drawer">
            <div class="drawer-header">
                <div class="drawer-title">Compliance Evaluation</div>
                <button class="drawer-close" onclick="closeDrawer()">&times;</button>
            </div>
            <div class="drawer-body" id="drawer-content">
                <!-- Content injected dynamically -->
            </div>
            <div class="drawer-footer" id="drawer-footer-actions">
                <!-- Action buttons injected dynamically -->
            </div>
        </div>

        <!-- Toast Notifications Container -->
        <div class="toast-container" id="toast-container"></div>

        <script>
            let pendingItems = [];
            let activeSessionId = null;
            let lastFetchedJson = '';

            async function fetchPendingApprovals() {
                const loader = document.getElementById('main-loader');
                const grid = document.getElementById('pending-grid');
                
                try {
                    const response = await fetch('/api/pending');
                    const rawData = await response.json();
                    
                    loader.style.display = 'none';
                    
                    if (rawData.error) {
                        showToast('Error fetching approvals: ' + rawData.error, 'error');
                        renderEmptyState('Failed to read data');
                        return;
                    }
                    
                    const stringified = JSON.stringify(rawData);
                    if (stringified === lastFetchedJson) {
                        // No changes, skip re-rendering to prevent any flicker
                        return;
                    }
                    
                    lastFetchedJson = stringified;
                    pendingItems = rawData;
                    
                    if (pendingItems.length === 0) {
                        renderEmptyState('All Clear!');
                        grid.style.display = 'none';
                    } else {
                        const existing = document.querySelector('.empty-state');
                        if (existing) existing.remove();
                        renderPendingCards();
                        grid.style.display = 'grid';
                    }
                } catch (error) {
                    loader.style.display = 'none';
                    if (!lastFetchedJson) {
                        showToast('Network error: ' + error.message, 'error');
                        renderEmptyState('Network Error');
                    }
                }
            }

            function renderEmptyState(title) {
                const main = document.getElementById('dashboard-main');
                
                // Clear any existing empty state first
                const existing = document.querySelector('.empty-state');
                if (existing) existing.remove();
                
                if (title === 'All Clear!') {
                    main.insertAdjacentHTML('beforeend', `
                        <div class="empty-state">
                            <div class="empty-icon">🎉</div>
                            <h3>All Expenses Approved</h3>
                            <p>Excellent work! All submitted expenses have been processed and compliance audited successfully. No human intervention is required at this time.</p>
                            <button class="btn btn-primary" onclick="window.location.reload()">
                                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="margin-right:8px;"><path d="M21.5 2v6h-6M21.34 15.57a10 10 0 1 1-.57-8.38l5.67-5.67"/></svg>
                                Refresh Queue
                            </button>
                        </div>
                    `);
                } else {
                    main.insertAdjacentHTML('beforeend', `
                        <div class="empty-state">
                            <div class="empty-icon">⚠️</div>
                            <h3>No Active Queue Connection</h3>
                            <p>The reasoning engine could not be resolved or listed properly. Double check your cloud credentials and the remote AGENT_RUNTIME_ID variable.</p>
                            <button class="btn btn-primary" onclick="window.location.reload()">Retry Scan</button>
                        </div>
                    `);
                }
            }

            function renderPendingCards() {
                const grid = document.getElementById('pending-grid');
                grid.innerHTML = '';
                
                pendingItems.forEach(item => {
                    const score = item.risk_assessment.risk_score;
                    let riskClass = 'risk-low';
                    if (score >= 8) riskClass = 'risk-high';
                    else if (score >= 4) riskClass = 'risk-med';
                    
                    const scoreDots = Array.from({length: 10}, (_, i) => 
                        `<div class="risk-dot ${i < score ? 'risk-dot-filled' : ''}"></div>`
                    ).join('');
                    
                    const cardHtml = `
                        <div class="card ${riskClass}" id="card-${item.session_id}">
                            <div class="card-header">
                                <div class="submitter-info">
                                    <span class="name">${item.expense.submitter}</span>
                                    <span class="user-id">User ID: ${item.user_id}</span>
                                    <span class="date">${item.expense.date}</span>
                                </div>
                                <span class="amount-tag">$${item.expense.amount.toFixed(2)}</span>
                            </div>
                            
                            <div class="card-body">
                                <span class="category-badge">${item.expense.category}</span>
                                <p class="card-desc">${item.expense.description}</p>
                                
                                <div class="risk-indicator-row">
                                    <div class="risk-text-side">
                                        <span class="risk-label">Risk Rating</span>
                                        <span class="risk-value-text">${score}/10</span>
                                    </div>
                                    <div class="risk-score-dot-bar">
                                        ${scoreDots}
                                    </div>
                                </div>
                            </div>
                            
                            <div class="card-actions">
                                <button class="btn btn-primary" onclick="openDrawer('${item.session_id}')">
                                    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                                        <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"></path>
                                        <polyline points="14 2 14 8 20 8"></polyline>
                                        <line x1="16" y1="13" x2="8" y2="13"></line>
                                        <line x1="16" y1="17" x2="8" y2="17"></line>
                                        <polyline points="10 9 9 9 8 9"></polyline>
                                    </svg>
                                    Compliance Review
                                </button>
                                <div style="display:flex; gap:8px;">
                                    <button class="btn btn-action btn-approve" onclick="submitAction('${item.session_id}', '${item.interrupt_id}', true, this)" title="Direct Approve">
                                        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"></polyline></svg>
                                    </button>
                                    <button class="btn btn-action btn-reject" onclick="submitAction('${item.session_id}', '${item.interrupt_id}', false, this)" title="Direct Reject">
                                        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><line x1="18" y1="6" x2="6" y2="18"></line><line x1="6" y1="6" x2="18" y2="18"></line></svg>
                                    </button>
                                </div>
                            </div>
                        </div>
                    `;
                    grid.insertAdjacentHTML('beforeend', cardHtml);
                });
            }

            function openDrawer(sessionId) {
                const item = pendingItems.find(i => i.session_id === sessionId);
                if (!item) return;
                
                activeSessionId = sessionId;
                const score = item.risk_assessment.risk_score;
                let ringColorClass = 'score-low';
                let scoreText = 'Low Risk';
                
                if (score >= 8) {
                    ringColorClass = 'score-high';
                    scoreText = 'Critical Risk';
                } else if (score >= 4) {
                    ringColorClass = 'score-med';
                    scoreText = 'Moderate Risk';
                }
                
                const factorsHtml = item.risk_assessment.risk_factors.map(f => `
                    <div class="factor-item">
                        <div class="factor-bullet"></div>
                        <span>${f}</span>
                    </div>
                `).join('') || '<p style="font-size:0.88rem;color:var(--text-muted);">No distinct policy risk factors flagged.</p>';
                
                const contentHtml = `
                    <div class="drawer-section">
                        <span class="drawer-section-title">Expense Summary</span>
                        <table style="width:100%; border-collapse:collapse; font-size:0.9rem;">
                            <tr style="border-bottom:1px solid rgba(255,255,255,0.04);"><td style="padding:8px 0; color:var(--text-muted);">Submitter</td><td style="text-align:right; font-weight:600;">${item.expense.submitter}</td></tr>
                            <tr style="border-bottom:1px solid rgba(255,255,255,0.04);"><td style="padding:8px 0; color:var(--text-muted);">User ID</td><td style="text-align:right; font-weight:600; color:#60a5fa;">${item.user_id}</td></tr>
                            <tr style="border-bottom:1px solid rgba(255,255,255,0.04);"><td style="padding:8px 0; color:var(--text-muted);">Amount</td><td style="text-align:right; font-weight:700; color:white;">$${item.expense.amount.toFixed(2)}</td></tr>
                            <tr style="border-bottom:1px solid rgba(255,255,255,0.04);"><td style="padding:8px 0; color:var(--text-muted);">Category</td><td style="text-align:right;"><span class="category-badge" style="margin:0;">${item.expense.category}</span></td></tr>
                            <tr><td style="padding:8px 0; color:var(--text-muted);">Incurred Date</td><td style="text-align:right; font-weight:600;">${item.expense.date}</td></tr>
                        </table>
                        <div style="margin-top:15px; padding-top:15px; border-top:1px solid rgba(255,255,255,0.04);">
                            <span style="font-size:0.78rem; text-transform:uppercase; color:var(--text-muted); display:block; margin-bottom:6px;">Description Notes</span>
                            <p style="font-size:0.88rem; line-height:1.4; color:#e5e7eb;">${item.expense.description}</p>
                        </div>
                    </div>
                    
                    <div class="drawer-section">
                        <span class="drawer-section-title">Security & Risk Analysis</span>
                        <div class="audit-radial-container">
                            <div class="audit-score-ring ${ringColorClass}">${score}/10</div>
                            <div class="score-desc-column">
                                <span class="score-heading" style="color: ${score >= 8 ? 'var(--danger)' : score >= 4 ? 'var(--warning)' : 'var(--success)'}">${scoreText}</span>
                                <span style="font-size:0.8rem; color:var(--text-muted);">Policy Audit Rating</span>
                            </div>
                        </div>
                    </div>
                    
                    <div class="drawer-section">
                        <span class="drawer-section-title">Identified Risk Factors</span>
                        <div class="factor-tag-list">
                            ${factorsHtml}
                        </div>
                    </div>
                    
                    <div class="drawer-section" style="margin-bottom:0;">
                        <span class="drawer-section-title">Audit Explanation</span>
                        <p class="audit-narrative">${item.risk_assessment.explanation}</p>
                    </div>
                `;
                
                const footerHtml = `
                    <button class="drawer-footer-btn drawer-btn-approve" onclick="submitAction('${item.session_id}', '${item.interrupt_id}', true, this)">
                        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"></polyline></svg>
                        Approve Expense
                    </button>
                    <button class="drawer-footer-btn drawer-btn-reject" onclick="submitAction('${item.session_id}', '${item.interrupt_id}', false, this)">
                        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><line x1="18" y1="6" x2="6" y2="18"></line><line x1="6" y1="6" x2="18" y2="18"></line></svg>
                        Reject Expense
                    </button>
                `;
                
                document.getElementById('drawer-content').innerHTML = contentHtml;
                document.getElementById('drawer-footer-actions').innerHTML = footerHtml;
                
                document.getElementById('drawer-overlay').classList.add('active');
                document.getElementById('compliance-drawer').classList.add('active');
            }

            function closeDrawer() {
                document.getElementById('drawer-overlay').classList.remove('active');
                document.getElementById('compliance-drawer').classList.remove('active');
                activeSessionId = null;
            }

            async function submitAction(sessionId, interruptId, approved, buttonElement) {
                // Prevent duplicate actions and show loading visual feedback
                const origHtml = buttonElement.innerHTML;
                buttonElement.disabled = true;
                buttonElement.style.opacity = '0.7';
                buttonElement.innerHTML = `<div class="spinner"></div> <span>Processing...</span>`;
                
                // Get the actual user_id of the session to avoid ownership mismatch on resumption
                const item = pendingItems.find(i => i.session_id === sessionId);
                const userId = item ? item.user_id : 'default-user';
                
                try {
                    const response = await fetch(`/api/action/${sessionId}`, {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ 
                            approved: approved, 
                            interrupt_id: interruptId,
                            user_id: userId
                        })
                    });
                    
                    const resData = await response.json();
                    
                    if (response.ok && resData.status === 'success') {
                        showToast(`Expense report ${approved ? 'APPROVED' : 'REJECTED'} successfully!`, 'success');
                        
                        // Close drawer if it was opened for this session
                        if (activeSessionId === sessionId) {
                            closeDrawer();
                        }
                        
                        // Animate and remove the card visually
                        const card = document.getElementById(`card-${sessionId}`);
                        if (card) {
                            card.style.transform = 'scale(0.9) translateY(20px)';
                            card.style.opacity = '0';
                            setTimeout(() => {
                                card.remove();
                                // Check if list is empty now
                                pendingItems = pendingItems.filter(i => i.session_id !== sessionId);
                                if (pendingItems.length === 0) {
                                    renderEmptyState('All Clear!');
                                    document.getElementById('pending-grid').style.display = 'none';
                                }
                            }, 400);
                        } else {
                            // If direct action trigger, reload page elements
                            await fetchPendingApprovals();
                        }
                    } else {
                        showToast('Execution failed: ' + (resData.detail || 'Unknown error'), 'error');
                        buttonElement.disabled = false;
                        buttonElement.style.opacity = '1';
                        buttonElement.innerHTML = origHtml;
                    }
                } catch (error) {
                    showToast('Connection failed: ' + error.message, 'error');
                    buttonElement.disabled = false;
                    buttonElement.style.opacity = '1';
                    buttonElement.innerHTML = origHtml;
                }
            }

            function showToast(message, type) {
                const container = document.getElementById('toast-container');
                const toastId = 'toast-' + Date.now();
                
                const toastHtml = `
                    <div class="toast toast-${type}" id="${toastId}">
                        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">
                            ${type === 'success' 
                                ? '<polyline points="20 6 9 17 4 12"></polyline>' 
                                : '<circle cx="12" cy="12" r="10"></circle><line x1="12" y1="8" x2="12" y2="12"></line><line x1="12" y1="16" x2="12.01" y2="16"></line>'}
                        </svg>
                        <span>${message}</span>
                    </div>
                `;
                container.insertAdjacentHTML('beforeend', toastHtml);
                
                const toast = document.getElementById(toastId);
                setTimeout(() => toast.classList.add('active'), 50);
                
                // Autoremove
                setTimeout(() => {
                    toast.classList.remove('active');
                    setTimeout(() => toast.remove(), 400);
                }, 4000);
            }

            // Perform automatic initial queue scan on document load and start background polling
            window.addEventListener('DOMContentLoaded', () => {
                fetchPendingApprovals();
                setInterval(fetchPendingApprovals, 5000);
            });
        </script>
    </body>
    </html>
    """
    return HTMLResponse(content=html_content)
