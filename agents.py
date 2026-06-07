"""
agents.py
---------
Defines the three-agent CrewAI assembly line:

  Agent 1 – Context Analyst        →  extraction_task
  Agent 2 – Document Architect     →  drafting_task
  Agent 3 – System Integrator      →  json_formatting_task

WorkflowCrew is the public interface consumed by app.py.
"""

from __future__ import annotations

import json
import os
import textwrap
from dataclasses import dataclass, field
from typing import Any

# ---------------------------------------------------------------------------
# Guard against missing CrewAI/LangChain at import time so Streamlit can
# still render the UI with an informative error rather than a hard crash.
# ---------------------------------------------------------------------------
try:
    from crewai import Agent, Crew, Process, Task
    from crewai.crews.crew_output import CrewOutput
    CREWAI_AVAILABLE = True
except ImportError:
    CREWAI_AVAILABLE = False
    # Provide dummy types so type-checkers don't explode
    Agent = object  # type: ignore
    Task  = object  # type: ignore
    Crew  = object  # type: ignore

try:
    from langchain_groq import ChatGroq
    LANGCHAIN_GROQ_AVAILABLE = True
except ImportError:
    LANGCHAIN_GROQ_AVAILABLE = False


# ===========================================================================
# LLM factory
# ===========================================================================

def _make_llm(api_key: str, model: str = "llama-3.1-70b-versatile", temperature: float = 0.3):
    """Return a LangChain ChatOpenAI instance."""
    if not LANGCHAIN_GROQ_AVAILABLE:
        raise ImportError(
            "langchain-openai is not installed. Run: pip install langchain-openai"
        )
    return ChatGroq=(
        model=model,
        temperature=temperature,
        groq_api_key=api_key,
    openai_api_base="https://api.groq.com/openai/v1",
         request_timeout=120,
         max_retries=3,
    )


# ===========================================================================
# Dataclass to hold structured crew outputs
# ===========================================================================

@dataclass
class WorkflowResult:
    extraction_output:     str = ""
    drafting_output:       str = ""
    json_output:           str = ""
    json_parsed:           dict = field(default_factory=dict)
    raw_crew_output:       str = ""
    success:               bool = True
    error_message:         str = ""


# ===========================================================================
# Task prompt templates
# ===========================================================================

_EXTRACTION_PROMPT = textwrap.dedent("""\
    You are analysing the following user voice transcript combined with
    retrieved document context.

    ## User Transcript
    {transcript}

    ## Retrieved Document Context
    {context}

    Your job:
    1. Identify ALL action items, tasks, and deliverables mentioned explicitly
       or implied by the transcript and supporting documents.
    2. For each action item extract:
       - Task description (clear, imperative verb)
       - Assigned person (if mentioned; otherwise 'Unassigned')
       - Deadline (if mentioned; otherwise 'TBD')
       - Priority (High / Medium / Low - infer from context)
    3. Summarise the overall objective of this workflow in 2-3 sentences.
    4. List any risks, dependencies, or open questions you notice.

    Format your output with clear sections:
    ### Overall Objective
    ### Action Items
    ### Risks & Open Questions
""")

_DRAFTING_PROMPT = textwrap.dedent("""\
    Based on the analyst's extraction below, draft a highly professional
    business communication artifact.

    ## Analyst Extraction
    {extraction_output}

    ## Original Transcript (for tone reference)
    {transcript}

    Instructions:
    - Determine the most appropriate document type: business email, project
      charter, meeting summary, or formal memo.
    - State the document type at the top.
    - Include: subject/title, greeting, body paragraphs, clear next steps,
      professional sign-off.
    - Tone: formal but warm; avoid corporate jargon.
    - Length: thorough but concise (300-500 words body).
""")

_JSON_FORMATTING_PROMPT = textwrap.dedent("""\
    Convert the extraction and draft outputs into a single, clean JSON payload
    suitable for insertion into a CRM or project-management database.

    ## Extraction Output
    {extraction_output}

    ## Draft Artifact
    {drafting_output}

    Return ONLY valid JSON (no markdown fences, no explanation) with this schema:
    {{
      "workflow_id":    "<uuid_placeholder>",
      "created_at":     "<ISO-8601 timestamp>",
      "objective":      "<one-sentence summary>",
      "action_items": [
        {{
          "id":          1,
          "task":        "<task description>",
          "assigned_to": "<name or Unassigned>",
          "deadline":    "<date or TBD>",
          "priority":    "<High|Medium|Low>",
          "status":      "open"
        }}
      ],
      "document_artifact": {{
        "type":    "<email|memo|charter|summary>",
        "subject": "<subject line>",
        "body":    "<full document body (escaped)>"
      }},
      "risks": ["<risk 1>", "<risk 2>"],
      "metadata": {{
        "source": "Voice-to-Workflow Suite",
        "agent_pipeline": "ContextAnalyst → DocumentArchitect → SystemIntegrator"
      }}
    }}
""")


# ===========================================================================
# WorkflowCrew
# ===========================================================================

class WorkflowCrew:
    """
    Orchestrates the three-agent CrewAI pipeline.

    Usage
    -----
    crew = WorkflowCrew(api_key="sk-...")
    result: WorkflowResult = crew.run(transcript="...", context="...")
    """

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o",
        verbose: bool = True,
    ) -> None:
        if not CREWAI_AVAILABLE:
            raise ImportError(
                "crewai is not installed. Run: pip install crewai"
            )
        self.api_key = api_key
        self.model   = model
        self.verbose = verbose
        self._llm    = _make_llm(api_key, model)

    # ------------------------------------------------------------------
    # Agent definitions
    # ------------------------------------------------------------------

    def _make_analyst(self) -> "Agent":
        return Agent(
            role="Lead Enterprise Context Analyst",
            goal=(
                "Analyse user transcripts and merge them with retrieved "
                "document context to extract precise objectives and action items."
            ),
            backstory=(
                "An expert analyst with 15 years in enterprise consulting who "
                "excels at parsing unstructured speech and matching it with "
                "existing company files to surface hidden details, tasks, "
                "dependencies, and risks."
            ),
            llm=self._llm,
            verbose=self.verbose,
            allow_delegation=False,
            max_iter=3,
        )

    def _make_architect(self) -> "Agent":
        return Agent(
            role="Senior Document and Email Creator",
            goal=(
                "Draft professional emails, contract updates, or project "
                "summaries based on the analyst's extraction."
            ),
            backstory=(
                "A master wordsmith and corporate communications specialist "
                "who has drafted formal business correspondence, project "
                "charters, and executive memos for Fortune 500 companies, "
                "always with perfect structure and tone."
            ),
            llm=self._llm,
            verbose=self.verbose,
            allow_delegation=False,
            max_iter=3,
        )

    def _make_integrator(self) -> Agent:
        return Agent(
            role="API Integration Agent",
            goal=(
                "Convert extracted tasks into structured JSON format to "
                "simulate database/CRM insertions."
            ),
            backstory=(
                "A seasoned backend engineer who bridges the gap between "
                "natural-language outputs and structured data systems. "
                "Produces valid, schema-compliant JSON that can be consumed "
                "by REST APIs, CRMs, or project-management platforms."
            ),
            llm=self._llm,
            verbose=self.verbose,
            allow_delegation=False,
            max_iter=3,
        )

    # ------------------------------------------------------------------
    # Task definitions
    # ------------------------------------------------------------------

    def _make_extraction_task(
        self, analyst: Agent, transcript: str, context: str
    ) -> Task:
        return Task(
            description=_EXTRACTION_PROMPT.format(
                transcript=transcript,
                context=context,
            ),
            expected_output=(
                "A structured analysis containing: overall objective, "
                "a numbered list of action items (each with task, assignee, "
                "deadline, priority), and a risks/open-questions section."
            ),
            agent=analyst,
        )

    def _make_drafting_task(
        self, architect: Agent, extraction_task: Task, transcript: str
    ) -> Task:
        return Task(
            description=_DRAFTING_PROMPT.format(
                extraction_output="{extraction_task_output}",
                transcript=transcript,
            ),
            expected_output=(
                "A complete, ready-to-send business communication artifact "
                "(email, memo, or charter) with subject, body, and sign-off."
            ),
            agent=architect,
            context=[extraction_task],
        )

    def _make_json_task(
        self,
        integrator: Agent,
        extraction_task: Task,
        drafting_task: Task,
        transcript: str,
    ) -> Task:
        return Task(
            description=_JSON_FORMATTING_PROMPT.format(
                extraction_output="{extraction_task_output}",
                drafting_output="{drafting_task_output}",
            ),
            expected_output=(
                "A single valid JSON object (no fences) matching the defined "
                "CRM schema with workflow_id, action_items array, "
                "document_artifact, risks, and metadata."
            ),
            agent=integrator,
            context=[extraction_task, drafting_task],
        )

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def run(self, transcript: str, context: str) -> WorkflowResult:
        """
        Execute the three-agent pipeline.

        Parameters
        ----------
        transcript : The user's text (from voice or direct input).
        context    : RAG passages formatted as a string.

        Returns
        -------
        WorkflowResult dataclass with per-agent outputs.
        """
        result = WorkflowResult()

        try:
            # Instantiate agents
            analyst    = self._make_analyst()
            architect  = self._make_architect()
            integrator = self._make_integrator()

            # Instantiate tasks
            extraction_task = self._make_extraction_task(analyst, transcript, context)
            drafting_task   = self._make_drafting_task(architect, extraction_task, transcript)
            json_task       = self._make_json_task(
                integrator, extraction_task, drafting_task, transcript
            )

            # Build and kick off the crew
            crew = Crew(
                agents=[analyst, architect, integrator],
                tasks=[extraction_task, drafting_task, json_task],
                process=Process.sequential,
                verbose=self.verbose,
            )

            crew_output: CrewOutput = crew.kickoff(
                inputs={"transcript": transcript, "context": context}
            )

            # ---- Parse outputs ----
            raw = str(crew_output)
            result.raw_crew_output = raw

            # CrewAI stores per-task outputs in crew_output.tasks_output
            tasks_output = getattr(crew_output, "tasks_output", [])

            if len(tasks_output) >= 1:
                result.extraction_output = str(tasks_output[0]).strip()
            if len(tasks_output) >= 2:
                result.drafting_output = str(tasks_output[1]).strip()
            if len(tasks_output) >= 3:
                json_raw = str(tasks_output[2]).strip()
                result.json_output = json_raw
                # Attempt to parse into a Python dict
                try:
                    # Strip potential markdown fences
                    cleaned = json_raw
                    for fence in ("```json", "```"):
                        cleaned = cleaned.replace(fence, "")
                    result.json_parsed = json.loads(cleaned.strip())
                except json.JSONDecodeError:
                    # Fall back: wrap raw text into a minimal schema
                    result.json_parsed = {
                        "raw_output": json_raw,
                        "parse_error": "Could not auto-parse JSON from agent output.",
                    }

            # Fallback: if per-task outputs weren't captured, use the final raw output
            if not result.extraction_output and not result.drafting_output:
                result.extraction_output = raw

            result.success = True

        except Exception as exc:
            result.success       = False
            result.error_message = str(exc)
            result.raw_crew_output = f"ERROR: {exc}"

        return result


# ===========================================================================
# Fallback: pure-OpenAI pipeline (no CrewAI) for resilience
# ===========================================================================

def run_openai_fallback(
    transcript: str, context: str, api_key: str, model: str = "gpt-4o"
) -> WorkflowResult:
    """
    Single-LLM fallback that mimics the three-agent pipeline when CrewAI
    is unavailable or encounters errors.  Each 'agent step' is a separate
    API call so the UI can still display per-step output.
    """
    from openai import OpenAI

    client = OpenAI(api_key=api_key,
    base_url="https;//api.groq.com/openai/v1"
    )
    result = WorkflowResult()

    def _call(system: str, user: str) -> str:
        resp = client.chat.completions.create(
            model=model,
            temperature=0.3,
            messages=[
                {"role": "system", "content": system},
                {"role": "user",   "content": user},
            ],
        )
        return resp.choices[0].message.content or ""

    try:
        # --- Step 1: Extraction ---
        result.extraction_output = _call(
            system=(
                "You are a Lead Enterprise Context Analyst. Extract action "
                "items, assignees, deadlines, and overall objective from the "
                "given transcript and document context."
            ),
            user=_EXTRACTION_PROMPT.format(
                transcript=transcript, context=context
            ),
        )

        # --- Step 2: Drafting ---
        result.drafting_output = _call(
            system=(
                "You are a Senior Document Creator. Draft a professional "
                "business email or memo based on the analyst extraction."
            ),
            user=_DRAFTING_PROMPT.format(
                extraction_output=result.extraction_output,
                transcript=transcript,
            ),
        )

        # --- Step 3: JSON formatting ---
        json_raw = _call(
            system=(
                "You are an API Integration Agent. Return ONLY valid JSON "
                "matching the provided schema - no markdown, no explanation."
            ),
            user=_JSON_FORMATTING_PROMPT.format(
                extraction_output=result.extraction_output,
                drafting_output=result.drafting_output,
            ),
        )
        result.json_output = json_raw
        try:
            cleaned = json_raw.replace("```json", "").replace("```", "").strip()
            result.json_parsed = json.loads(cleaned)
        except json.JSONDecodeError:
            result.json_parsed = {"raw_output": json_raw, "parse_error": "JSON parse failed"}

        result.success = True

    except Exception as exc:
        result.success       = False
        result.error_message = str(exc)

    return result
