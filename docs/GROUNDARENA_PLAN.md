# GroundArena — verifier-as-spine technical plan

This document records the project's pivot from **PolicyArena** (a statistically-validated,
policy-compliant orchestration-only baseline) to **GroundArena** (a learned
compliance-grounding verifier that doubles as a process reward and an inference-time gate).
PolicyArena remains the orchestration-only baseline used in ablations.

## 0. Calibration

Target: in the head-tier LLM / Agent / RAG engineer candidate pool, become a project that is
clearly stronger than the median (a "RAG bot" or a basic function-calling agent). What
differentiates: actually trained something (RL/DPO), can talk about the training mechanism and
its failure modes, evaluation is rigorous and externally credible, multi-modal + multi-agent
structure, deployable. **Finished > big.** A converged system with a small core that demonstrably
works beats an ambitious system with four learned components left half-done.

## 1. Positioning

Reframed core claim, using the 2025–2026 frontier vocabulary:

> Make **grounding + compliance** a **learned verifiable / process reward**: train a verifier to
> judge whether a proposed tool call is grounded in retrieved evidence and compliant with
> policy. The verifier acts simultaneously as the **GRPO reward signal during training** and as
> the **inference-time gate**. The headline metric is policy-compliant tool-call success rate,
> which beats an orchestration-only baseline while lowering ungrounded/violating actions.

Talk about this as **process reward / RLVR**, not "enterprise compliance" — the latter is the
concrete instantiation, not the contribution.

## 2. Three-tier discipline (the most important rule)

| Tier | What | Why |
| --- | --- | --- |
| **Core (must do)** | Learned **compliance-grounding verifier**, used as both GRPO reward and inference gate. | Headline. All ablations centre on this one component. |
| **Breadth (do, but ties into core)** | Learned **router** (text vs multimodal) driven by verifier score/uncertainty; **multimodal worker** (Qwen2.5-VL + ColPali-style retrieval) for screenshot/PDF tasks. | Hits "multimodal + multi-agent" expectations on JDs. Tied into the core so they are not bolt-ons. |
| **Stretch (cut if budget tight)** | Multi-agent debate / repair loop on top of the verifier gate. | Optional; does not affect whether the main claim stands. |

RL goes through **GRPO only**. DPO is fallback-only when Gate 2 fails — see §7.

## 3. Architecture: the verifier is the spine

A single learned verifier serves three roles, so the whole system is one coherent contribution:

1. **Text tasks** — scores `(grounding, compliance)` for a proposed tool call. This score is the GRPO reward during training and the gate during inference.
2. **Multimodal tasks** — scores visual grounding (does the action reference the correct region of a screenshot/document?). Same training/gating dual role.
3. **Drives the router** — verifier score and its uncertainty decide whether to escalate from the text worker to the multimodal worker. The router is *derived from* the verifier, not a separate component.

```
Orchestrator (LangGraph)
        │
     Router (verifier-driven)
     ├── Text worker (Qwen3-8B, GRPO-trained) ── Milvus hybrid RAG
     └── Multimodal worker (Qwen2.5-VL-7B, QLoRA) ── ColPali-style visual retrieval
        │
     Verifier (learned grounding+compliance scorer)
        │  ├─ Train-time:  GRPO reward
        │  └─ Infer-time:  gate; reject → optional debate/repair (stretch)
        ▼
     Final action
```

## 4. Reward design (anti-Goodhart)

Pure verifier-as-reward gets gamed (Search-R1 documents the "spam plausible retrieval queries" failure mode). Compose:

```
r = r_outcome
  + alpha * s_verify(grounding, compliance)
  - beta  * KL(pi_theta || pi_ref)
```

- `r_outcome ∈ {0,1}` — real task success (sparse but ungameable by the verifier).
- `s_verify` — learned verifier dense score, for shaping.
- KL keeps policy near the reference; reported as an explicit ablation alongside the others.
- Search-R1 retrieved-token masking — do not credit retrieved tokens in policy gradient.

Quantify and report any residual reward hacking; do not bury it.

## 5. Stack

| Component | Choice |
| --- | --- |
| Text worker | Qwen3-8B, QLoRA + GRPO (TRL or verl) |
| Verifier | Qwen3-4B LoRA. SFT on synthetic paired (grounded/ungrounded, compliant/violating) examples first. |
| Multimodal worker | Qwen2.5-VL-7B (QLoRA) |
| Rollout | vLLM (the RL bottleneck is rollout — keep task set small enough to fit) |
| Retrieval | Milvus hybrid (text) + ColPali-style late interaction over page images |
| Orchestration | LangGraph (node policies are *trained*, not prompt-only) |
| Serving | vLLM / SGLang behind FastAPI |
| Infra | Docker Compose, observability stack already in repo |

QLoRA throughout — sequential loading for 8B and 7B-VL on 48 GB.

## 6. Evaluation

Self-built benchmark alone is double-edged. **Always pair with at least one public benchmark.**

- Tool-calling / agent: **BFCL** or **τ-bench** (English; credibility-anchor, not the headline).
- Visual document: **ViDoSeek / ViDoRe**.
- Self-built 32-task Chinese benchmark: kept, used specifically for policy-compliance dimension (public benchmarks usually don't cover this).

Baselines (≥4):
1. Single LLM ReAct
2. Orchestration-only (= original PolicyArena)
3. MoA (no training)
4. **Prompt-only verifier** — the critical control proving learned > prompt.

Ablations:
- verifier role: gate-only vs reward-only vs both
- router: on / off
- modality: text-only vs +multimodal
- reward decomposition: outcome-only vs verifier-only vs composite

Metrics: policy-compliance success rate, violation rate, grounding precision — each with paired bootstrap CI + McNemar (paired tasks) + Holm-Bonferroni (across metric families). Report failure modes and reward-hacking residuals.

## 7. Stop-loss gates (frozen before burning GPU budget)

- **Gate 1 — verifier quality.** If SFT verifier does not significantly beat random AND significantly beat prompt-verifier on a held-out paired set, **stop**. Improve the verifier's data/training before touching GRPO.
- **Gate 2 — core contribution.** If "verifier as reward" vs "verifier as gate-only" has a 95% CI overlapping 0 on policy-compliance success rate, **GRPO has no detectable lift**. Fallback: "DPO-only + verifier gate" (still a method, still falsifiable). Redirect saved budget to multimodal breadth.

## 8. Compute & schedule

Single 48 GB vGPU + RTX 5090 32 GB. 8B QLoRA + GRPO fits 48 GB with vLLM rollout. Main + ablations on the order of several GPU-days; no precise number promised.

- **Phase 0** — Rebuild PolicyArena as orchestration-only baseline (already in repo).
- **Phase 1** — Synthetic paired data; SFT verifier (text + visual grounding). Pass Gate 1.
- **Phase 2** — GRPO worker with composite reward + retrieved-token masking. Pass Gate 2.
- **Phase 3** — Multimodal worker + ColPali retrieval + verifier-driven router; public benchmark hookup.
- **Phase 4** — Ablations + 6–8 page tech report.

## 9. Packaging (real differentiator on this leaderboard)

- 6–8 page tech report: contribution, architecture diagram, ablation table, CIs, public + self-built benchmark results, reward-hacking analysis.
- Clean, reproducible repo: Docker Compose, fixed seeds, training logs, three-tier component map.
- End-to-end callable service (FastAPI + vLLM/SGLang).
- README labels components by tier so the core jumps out.

## 10. One-line outward positioning

> I turn grounding and compliance into a learned verifiable reward: a verifier judges whether a
> tool call is grounded in evidence and policy-compliant, and serves as both the GRPO reward
> and the inference gate. To resist reward hacking I compose outcome + verifier + KL and
> quantify residual hacking. The same verifier drives the multimodal escalation router. The
> core is a *trained process reward*, not a LangGraph demo.

## References

Search-R1 (2503.09516); ParallelSearch (2508.09303); Tongyi DeepResearch (2510.24701);
Mixture-of-Agents (2406.04692); multi-agent debate (2305.14325); AFlow (2410.10762);
Multi-Agent Design (2502.02533); UI-TARS (2501.12326, 2509.02544); ColPali (2407.01449);
ViDoRe v2 (2505.17166); ViDoRAG (2502.18017); VisRAG (2410.10594); Self-RAG (2310.11511);
BFCL / τ-bench public anchors.
