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
import logging
import os
from typing import Any

import vertexai
from dotenv import load_dotenv
from google.adk.artifacts import GcsArtifactService, InMemoryArtifactService
from google.cloud import logging as google_cloud_logging
from vertexai.agent_engines.templates.adk import AdkApp

from expense_agent.agent import app as adk_app
from expense_agent.app_utils.telemetry import setup_telemetry
from expense_agent.app_utils.typing import Feedback

# Load environment variables from .env file at runtime
load_dotenv()


class AgentEngineApp(AdkApp):
    def set_up(self) -> None:
        """Initialize the agent engine app with logging and telemetry."""
        vertexai.init()
        setup_telemetry()
        super().set_up()
        logging.basicConfig(level=logging.INFO)
        logging_client = google_cloud_logging.Client()
        self.logger = logging_client.logger(__name__)
        if gemini_location:
            os.environ["GOOGLE_CLOUD_LOCATION"] = gemini_location

    def register_feedback(self, feedback: dict[str, Any]) -> None:
        """Collect and log feedback."""
        feedback_obj = Feedback.model_validate(feedback)
        self.logger.log_struct(feedback_obj.model_dump(), severity="INFO")

    def register_operations(self) -> dict[str, list[str]]:
        """Registers the operations of the Agent."""
        operations = super().register_operations()
        operations[""] = [*operations.get("", []), "register_feedback", "query"]
        return operations

    def query(
        self,
        *,
        message: Any,
        user_id: str,
        session_id: str | None = None,
        **kwargs
    ) -> dict[str, Any]:
        """Synchronously processes queries from reasoning engine, making it compatible with Pub/Sub push."""
        import asyncio
        import random
        import threading
        
        if not session_id:
            session_id = str(random.randint(1000000000000000000, 9223372036854775807))
            
        print(f"--- [Query Operation START] Session ID: {session_id} | User ID: {user_id} ---")
        
        events = []
        exception = None
        
        def run_in_thread():
            nonlocal exception
            try:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                
                async def _run():
                    evs = []
                    async for event in self.async_stream_query(
                        message=message,
                        user_id=user_id,
                        session_id=session_id,
                        **kwargs
                    ):
                        evs.append(event)
                    return evs
                    
                nonlocal events
                events = loop.run_until_complete(_run())
                loop.close()
            except Exception as e:
                exception = e
                
        thread = threading.Thread(target=run_in_thread)
        thread.start()
        thread.join()
        
        if exception:
            raise exception
            
        print(f"--- [Query Operation END] Generated {len(events)} events for {session_id} ---")
        return {"status": "success", "session_id": session_id, "events": events}

    def clone(self) -> "AgentEngineApp":
        """Returns a clone of the Agent Runtime application."""
        return self


gemini_location = os.environ.get("GOOGLE_CLOUD_LOCATION")
logs_bucket_name = os.environ.get("LOGS_BUCKET_NAME")
agent_runtime = AgentEngineApp(
    app=adk_app,
    artifact_service_builder=lambda: (
        GcsArtifactService(bucket_name=logs_bucket_name)
        if logs_bucket_name
        else InMemoryArtifactService()
    ),
)
