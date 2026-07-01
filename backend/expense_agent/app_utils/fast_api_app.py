# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import base64
import json
import logging
import os
import urllib.request
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# ==============================================================================
# TELEMETRY & LOGGING CONFIGURATION
# ==============================================================================
# Checklist Requirement: Telemetry: Set otel_to_cloud=False
os.environ["OTEL_TO_CLOUD"] = "False"

# Checklist Requirement: Logging: Use standard Python logging for console logs
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("ambient_expense_service")

# ==============================================================================
# FASTAPI APP INITIALIZATION
# ==============================================================================
app = FastAPI(
    title="ambient-expense-agent",
    description="Local web service that accepts Pub/Sub trigger events and processes them through our ADK 2.0 graph workflow."
)

# ==============================================================================
# PYDANTIC SCHEMAS FOR PUBSUB PAYLOAD
# ==============================================================================
class PubSubMessage(BaseModel):
    data: Any = None
    messageId: str | None = None
    attributes: dict[str, str] | None = None

class PubSubPayload(BaseModel):
    message: PubSubMessage
    subscription: str | None = None

# ==============================================================================
# ENDPOINT IMPLEMENTATION
# ==============================================================================
@app.post("/")
async def handle_pubsub(payload: dict[str, Any]):
    """Receives Pub/Sub push subscription messages, extracts the expense payload, 

    normalizes the subscription name, and executes the ADK 2.0 Graph Workflow.
    """
    logger.info(f"Incoming raw request payload: {json.dumps(payload)}")
    
    # 1. Parse and normalize the subscription path
    subscription_raw = payload.get(
        "subscription", "projects/unknown-project/subscriptions/local-trigger-sub"
    )
    
    # Gotcha: Normalize the fully-qualified subscription path down to a short name
    # e.g., 'projects/p/subscriptions/expense-reports-sub' -> 'expense-reports-sub'
    subscription_short = subscription_raw.split("/")[-1] if "/" in subscription_raw else subscription_raw
    
    # 2. Extract message wrapper details if wrapped in standard Pub/Sub envelope
    message_wrapper = payload.get("message")
    
    if isinstance(message_wrapper, dict):
        message_id = message_wrapper.get("messageId", "msg-local")
        raw_data = message_wrapper.get("data")
    else:
        message_id = "msg-local"
        raw_data = payload  # Assume raw JSON payload was sent directly for testing
        
    logger.info(f"Normalized subscription path to short name: '{subscription_short}'")
    logger.info(f"Extracted message ID: '{message_id}'")
    
    # Construct a highly readable, unique session ID based on the normalized short subscription name
    session_id = f"{subscription_short}-{message_id}"
    user_id = "user"
    
    logger.info(f"Initializing workflow execution. User ID: '{user_id}' | Session ID: '{session_id}'")
    
    # If raw_data is a dictionary or list, serialize it to JSON string for the START node
    if isinstance(raw_data, (dict, list)):
        query_str = json.dumps(raw_data)
    else:
        query_str = str(raw_data)
        
    # Attempt to delegate to DevServer on port 8085 to preserve telemetry traces
    use_delegation = False
    devserver_base_url = "http://127.0.0.1:8085"
    
    try:
        req_health = urllib.request.Request(f"{devserver_base_url}/health", method="GET")
        with urllib.request.urlopen(req_health, timeout=2.0) as resp:
            health_data = json.loads(resp.read().decode("utf-8"))
            if health_data.get("status") == "ok":
                use_delegation = True
    except Exception as e:
        logger.warning(f"Could not connect to DevServer on port 8085: {e}. Falling back to local execution.")

    if use_delegation:
        logger.info("Delegating workflow execution to DevServer on port 8085 to preserve telemetry traces.")
        try:
            # Create session on DevServer
            create_url = f"{devserver_base_url}/apps/expense_agent/users/{user_id}/sessions/{session_id}"
            req_create = urllib.request.Request(
                create_url,
                data=b"{}",
                headers={"Content-Type": "application/json"},
                method="POST"
            )
            with urllib.request.urlopen(req_create, timeout=5.0) as resp:
                _ = resp.read()
            
            # Execute workflow via /run on DevServer
            run_url = f"{devserver_base_url}/run"
            run_data = {
                "app_name": "expense_agent",
                "user_id": user_id,
                "session_id": session_id,
                "new_message": {
                    "role": "user",
                    "parts": [{"text": query_str}]
                }
            }
            req_run = urllib.request.Request(
                run_url,
                data=json.dumps(run_data).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST"
            )
            with urllib.request.urlopen(req_run, timeout=30.0) as resp:
                res_events = json.loads(resp.read().decode("utf-8"))

            pending_interrupt = None
            paused_at_node = None
            
            for event in res_events:
                node_info = event.get("node_info") or event.get("nodeInfo")
                node_name = None
                if node_info:
                    node_name = node_info.get("name")
                    if not node_name and node_info.get("path"):
                        path = node_info.get("path")
                        if "/" in path:
                            last_seg = path.split("/")[-1]
                        else:
                            last_seg = path
                        node_name = last_seg.split("@")[0] if "@" in last_seg else last_seg
                
                if node_name:
                    logger.info(f"  [Node Execution] '{node_name}' successfully completed.")
                
                content = event.get("content")
                if content and isinstance(content, dict):
                    parts = content.get("parts", [])
                    for part in parts:
                        if isinstance(part, dict):
                            fc = part.get("function_call") or part.get("functionCall")
                            if fc and isinstance(fc, dict):
                                name = fc.get("name")
                                if name == "adk_request_input":
                                    pending_interrupt = fc.get("id")
                                    paused_at_node = node_name or "unknown"
                                    logger.info(
                                        f"  [Workflow Suspended] Node: '{paused_at_node}' | Waiting for input ID: '{pending_interrupt}'"
                                    )

            if pending_interrupt:
                return {
                    "status": "PAUSED",
                    "message": "Workflow paused on manual human review checkpoint.",
                    "session_id": session_id,
                    "user_id": user_id,
                    "interrupt_id": pending_interrupt,
                    "node": paused_at_node
                }
            else:
                # Fetch final state / outcome
                get_url = f"{devserver_base_url}/apps/expense_agent/users/{user_id}/sessions/{session_id}"
                req_get = urllib.request.Request(get_url, method="GET")
                with urllib.request.urlopen(req_get, timeout=5.0) as resp:
                    session_obj = json.loads(resp.read().decode("utf-8"))
                
                state = session_obj.get("state", {})
                outcome = state.get("outcome", {})
                return {
                    "status": "COMPLETED",
                    "message": "Workflow finished execution.",
                    "session_id": session_id,
                    "outcome": outcome
                }

        except Exception as delegation_err:
            logger.error(f"Delegation to DevServer failed: {delegation_err}. Falling back to local runner.")
            use_delegation = False

    # Fallback to local Runner execution if DevServer is down or delegation failed
    if not use_delegation:
        from google.adk.runners import Runner
        from google.adk.artifacts.in_memory_artifact_service import InMemoryArtifactService
        from google.adk.memory.in_memory_memory_service import InMemoryMemoryService
        from google.adk.sessions.sqlite_session_service import SqliteSessionService
        from google.genai import types
        from expense_agent.agent import app as adk_app
        
        # Compute the session.db path relative to this file
        current_dir = os.path.dirname(os.path.abspath(__file__))
        db_path = os.path.join(current_dir, ".adk", "session.db")
        
        session_service = SqliteSessionService(db_path=db_path)
        artifact_service = InMemoryArtifactService()
        memory_service = InMemoryMemoryService()
        
        runner = Runner(
            app=adk_app,
            session_service=session_service,
            artifact_service=artifact_service,
            memory_service=memory_service
        )
        
        # Create the session inside the runner
        await runner.session_service.create_session(
            app_name="expense_agent", user_id=user_id, session_id=session_id
        )
        
        new_message = types.Content(
            role="user", parts=[types.Part.from_text(text=query_str)]
        )
        
        events_generated = []
        pending_interrupt = None
        paused_at_node = None
        
        # Programmatically run the workflow graph
        async for event in runner.run_async(
            user_id=user_id,
            session_id=session_id,
            new_message=new_message
        ):
            events_generated.append(event)
            node_name = event.node_info.name if event.node_info else "System"
            
            # Log node execution using standard Python logger
            if event.node_info:
                logger.info(f"  [Node Execution] '{node_name}' successfully completed.")
                
            # Detect if we paused on a Human-in-the-loop RequestInput interrupt
            if event.content and event.content.parts:
                for part in event.content.parts:
                    if part.function_call and part.function_call.name == "adk_request_input":
                        pending_interrupt = part.function_call.id
                        paused_at_node = node_name
                        logger.info(
                            f"  [Workflow Suspended] Node: '{node_name}' | Waiting for input ID: '{pending_interrupt}'"
                        )
                        
        # Build and return the response status
        if pending_interrupt:
            return {
                "status": "PAUSED",
                "message": "Workflow paused on manual human review checkpoint.",
                "session_id": session_id,
                "user_id": user_id,
                "interrupt_id": pending_interrupt,
                "node": paused_at_node
            }
        else:
            # Retrieve final result from session's state database
            session_obj = await runner.session_service.get_session(
                app_name="expense_agent", user_id=user_id, session_id=session_id
            )
            outcome = session_obj.state.get("outcome", {})
            return {
                "status": "COMPLETED",
                "message": "Workflow finished execution.",
                "session_id": session_id,
                "outcome": outcome
            }

# Main entrypoint to serve locally on port 8080 as requested
if __name__ == "__main__":
    import uvicorn
    
    logger.info("Starting Ambient Expense Service on port 8080...")
    uvicorn.run(app, host="127.0.0.1", port=8080)
