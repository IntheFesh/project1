"""Smoke tests: every package/module imports cleanly."""

import importlib

import pytest

MODULES = [
    "common.config",
    "agent",
    "agent.state",
    "agent.graph",
    "agent.nodes.planner",
    "agent.nodes.tool_select",
    "agent.nodes.tool_executor",
    "agent.nodes.policy_check",
    "agent.nodes.responder",
    "agent.tools.schemas",
    "agent.tools.registry",
    "agent.tools.services",
    "agent.policies.rules",
    "serving.client",
    "rag.text",
    "rag.embeddings",
    "rag.ingest",
    "rag.index",
    "rag.retrieve",
    "rag.rerank",
    "rag.pipeline",
    "api.main",
    "api.auth",
    "api.ratelimit",
    "observability.tracing",
    "observability.prompts",
    "finetune.build_sft_data",
    "finetune.train_lora",
    "finetune.train_grpo",
    "eval.passk",
    "eval.bootstrap",
    "eval.metrics",
    "eval.harness",
    "eval.tasks",
    "eval.stats",
    "eval.report",
    "eval.gate",
    "eval.run_tau2",
    "eval.run_bfcl",
    "eval.rag_triad",
    "eval.gate1_verifier",
    "eval.gate2_reward",
    "eval.ablations",
    "agent.verifier",
    "agent.verifier.scorer",
    "agent.router",
    "agent.multimodal",
    "agent.multimodal.worker",
    "agent.nodes.verify",
    "rag.visual",
    "finetune.build_verifier_data",
    "finetune.train_verifier",
]


@pytest.mark.parametrize("module", MODULES)
def test_import(module: str) -> None:
    importlib.import_module(module)
