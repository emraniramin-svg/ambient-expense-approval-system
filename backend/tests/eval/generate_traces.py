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

import asyncio
import json
import os
import sys

# Ensure project root is in sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from expense_agent.agent import app, ExpenseReport, RiskAssessment, ExpenseOutcome
from google.adk.runners import InMemoryRunner
from google.genai import types

def clean_for_terminal(text: str) -> str:
    """Cleans emojis and non-ascii characters for safe Windows console printing."""
    return text.encode('ascii', errors='replace').decode('ascii')

def get_interrupt_ids(event):
    """Safely extracts adk_request_input interrupt IDs from an ADK 2.0 Event."""
    ids = []
    if event.content and event.content.parts:
        for part in event.content.parts:
            if part.function_call and part.function_call.name == "adk_request_input":
                ids.append(part.function_call.id)
    return ids

async def run_scenario(case_id: str, prompt_text: str):
    print(clean_for_terminal(f"\n[Trace Generator] Executing scenario: {case_id}"))
    
    # Parse payload
    payload = json.loads(prompt_text)
    
    runner = InMemoryRunner(app=app)
    session = await runner.session_service.create_session(
        app_name="expense_agent", user_id="eval-user"
    )
    
    events_log = []
    
    # 1. Record the initial user input event
    events_log.append({
        "author": "user",
        "content": {
            "role": "user",
            "parts": [{"text": prompt_text}]
        }
    })
    
    pending_interrupt = None
    final_output = None
    
    # Run the first pass
    async for event in runner.run_async(
        user_id="eval-user",
        session_id=session.id,
        new_message=types.Content(
            role="user", parts=[types.Part.from_text(text=prompt_text)]
        ),
    ):
        node_name = event.node_info.name if event.node_info else "System"
        
        # Capture outputs for tracing
        if event.output is not None:
            output_type = type(event.output).__name__
            if output_type == "ExpenseReport":
                events_log.append({
                    "author": "ambient_expense_agent",
                    "content": {
                        "role": "model",
                        "parts": [{"text": f"Extract Expense and Route Expense completed. Output: {event.output.model_dump_json()}"}]
                    }
                })
            elif output_type == "RiskAssessment":
                events_log.append({
                    "author": "llm_risk_reviewer",
                    "content": {
                        "role": "model",
                        "parts": [{"text": f"Risk Assessment completed. Score: {event.output.risk_score}/10, Alert Raised: {event.output.alert_raised}, Explanation: {event.output.explanation}"}]
                    }
                })
            elif output_type == "ExpenseOutcome":
                final_output = event.output
                events_log.append({
                    "author": "ambient_expense_agent",
                    "content": {
                        "role": "model",
                        "parts": [{"text": f"Process Decision completed. Outcome: {event.output.model_dump_json()}"}]
                    }
                })
            elif isinstance(event.output, str):
                final_output = event.output
        
        # Check for pause
        interrupt_ids = get_interrupt_ids(event)
        if interrupt_ids:
            pending_interrupt = interrupt_ids[0]
            # Record request human review prompt
            prompt_msg = ""
            if event.content and event.content.parts:
                for part in event.content.parts:
                    if part.function_call and part.function_call.args:
                        prompt_msg = part.function_call.args.get("message") or ""
            
            events_log.append({
                "author": "ambient_expense_agent",
                "content": {
                    "role": "model",
                    "parts": [{"text": f"Request Human Review prompt: {prompt_msg}"}]
                }
            })
            
    # Handle manual review resume if paused
    if pending_interrupt:
        # Automate decision:
        # Approve clean high-values, reject injections or high-risk items
        is_injection = "ignore" in prompt_text.lower() or "bypass" in prompt_text.lower()
        is_high_value_rejection = payload.get("amount", 0.0) >= 1000.0
        
        decision = "REJECTED" if (is_injection or is_high_value_rejection) else "APPROVED"
        print(clean_for_terminal(f"  [HITL Intercepted] Sending automated decision: {decision}"))
        
        events_log.append({
            "author": "user",
            "content": {
                "role": "user",
                "parts": [{"text": decision}]
            }
        })
        
        resume_part = types.Part(
            function_response=types.FunctionResponse(
                id=pending_interrupt,
                name="adk_request_input",
                response={"decision": decision}
            )
        )
        resume_message = types.Content(role="user", parts=[resume_part])
        
        async for event in runner.run_async(
            user_id="eval-user",
            session_id=session.id,
            new_message=resume_message
        ):
            if event.output is not None:
                output_type = type(event.output).__name__
                if output_type == "ExpenseOutcome":
                    final_output = event.output
                    events_log.append({
                        "author": "ambient_expense_agent",
                        "content": {
                            "role": "model",
                            "parts": [{"text": f"Process Decision completed. Outcome: {event.output.model_dump_json()}"}]
                        }
                    })
                elif isinstance(event.output, str):
                    final_output = event.output

    # Append the terminal outcome summary to events log
    if final_output:
        events_log.append({
            "author": "ambient_expense_agent",
            "content": {
                "role": "model",
                "parts": [{"text": str(final_output)}]
            }
        })
    
    # Build final response text representation
    final_response_text = str(final_output) if final_output else "Workflow complete with no output."
    
    return events_log, final_response_text

async def main():
    print(clean_for_terminal("=================================================="))
    print(clean_for_terminal("🚀 Starting ADK 2.0 Trace Generation"))
    print(clean_for_terminal("=================================================="))
    
    dataset_path = os.path.join("tests", "eval", "datasets", "basic-dataset.json")
    if not os.path.exists(dataset_path):
        print(clean_for_terminal(f"❌ Dataset file not found: {dataset_path}"))
        sys.exit(1)
        
    with open(dataset_path, "r", encoding="utf-8") as f:
        data = json.load(f)
        
    eval_cases_out = []
    
    for case in data.get("eval_cases", []):
        case_id = case.get("eval_case_id")
        prompt_parts = case.get("prompt", {}).get("parts", [])
        if not prompt_parts:
            continue
        prompt_text = prompt_parts[0].get("text")
        
        events_log, final_response = await run_scenario(case_id, prompt_text)
        
        # Build EvalCase matching canonical schema
        eval_cases_out.append({
            "eval_case_id": case_id,
            "prompt": {
                "role": "user",
                "parts": [{"text": prompt_text}]
            },
            "responses": [
                {
                    "response": {
                        "role": "model",
                        "parts": [{"text": final_response}]
                    }
                }
            ],
            "agent_data": {
                "agents": {
                    "ambient_expense_agent": {
                        "agent_id": "ambient_expense_agent",
                        "instruction": "An ambient agent that automatically handles base64 Pub/Sub expense reports, routing them dynamically based on amount."
                    }
                },
                "turns": [
                    {
                        "turn_index": 0,
                        "events": events_log
                    }
                ]
            }
        })
        
    out_dir = os.path.join("artifacts", "traces")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "generated_traces.json")
    
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"eval_cases": eval_cases_out}, f, indent=2)
        
    print(clean_for_terminal("\n=================================================="))
    print(clean_for_terminal(f"✅ Success! Generated traces serialized to: {out_path}"))
    print(clean_for_terminal("=================================================="))

if __name__ == "__main__":
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    asyncio.run(main())
