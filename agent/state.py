"""Typed state schema threaded through the LangGraph nodes."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

Role = Literal["system", "user", "assistant", "tool"]


class Message(BaseModel):
    """A single chat message in the running conversation."""

    role: Role
    content: str
    name: str | None = None


class ToolCall(BaseModel):
    """A structured tool call proposed by the model."""

    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class PolicyViolation(BaseModel):
    """A recorded policy violation; any violation makes the turn a FAILURE."""

    rule_id: str
    message: str


class Citation(BaseModel):
    """A grounding citation returned by the RAG subgraph."""

    doc_id: str
    score: float
    snippet: str


class VerifierTrace(BaseModel):
    """One verifier verdict recorded on the agent state.

    Stored verbatim so eval/ablations can replay it (e.g. compare verifier-as-gate
    vs verifier-as-reward without re-running rollouts).
    """

    grounding: float
    compliance: float
    uncertainty: float
    accept: bool
    rationale: str = ""
    backend: str = "unknown"


class AgentState(BaseModel):
    """End-to-end state for one agent turn (planner -> ... -> verify -> responder)."""

    messages: list[Message] = Field(default_factory=list)
    plan: str | None = None
    selected_tool: ToolCall | None = None
    tool_result: dict[str, Any] | None = None
    citations: list[Citation] = Field(default_factory=list)
    violations: list[PolicyViolation] = Field(default_factory=list)
    final_answer: str | None = None
    # Multi-step loop bookkeeping (used when max_steps > 1; see agent/graph.py).
    steps: int = 0
    tool_history: list[dict[str, Any]] = Field(default_factory=list)
    executed_tools: list[ToolCall] = Field(default_factory=list)
    # Per-turn override for tool_choice ('auto' | 'required' | None). Set by eval scorer.
    tool_choice_override: str | None = None
    # --- GroundArena verifier spine -------------------------------------
    # Verifier verdicts in order of the executed_tools (one per executed tool).
    verifier_trace: list[VerifierTrace] = Field(default_factory=list)
    # Whether the most recent verifier verdict gated the action.
    verifier_blocked: bool = False
    # Visual evidence attached at the start of the turn (for the multimodal worker).
    visual_evidence: list[dict[str, Any]] = Field(default_factory=list)
    # Router decision for this turn (set by `route_modality`).
    modality: str = "text"

    @property
    def policy_ok(self) -> bool:
        """True iff no policy violation has been recorded this turn."""
        return len(self.violations) == 0

    @property
    def acted_tool(self) -> ToolCall | None:
        """The tool the agent actually used this turn — multi-step aware.

        Under the multi-step loop (``max_steps > 1``) a turn typically ends with a direct
        answer, so ``selected_tool`` is ``None`` while ``executed_tools`` records what ran.
        Callers that want "the tool the agent used" (eval harness, API trace, scenario
        tests) should read this, not ``selected_tool``. Falls back to the current proposal
        when nothing executed yet, and is ``None`` when the agent answered with no tool.
        """
        return self.executed_tools[-1] if self.executed_tools else self.selected_tool

    def last_user_text(self) -> str:
        """Return the most recent user message content (empty string if none)."""
        for message in reversed(self.messages):
            if message.role == "user":
                return message.content
        return ""
