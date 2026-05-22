# InterviewSim-Style Benchmark Workflow

This repository includes scripts used to construct and evaluate an InterviewSim-style personality simulation benchmark from interview Q&A.

## Dataset construction

The benchmark pipeline supports:

- collecting interview transcripts from web and YouTube-derived sources;
- extracting speaker-grounded Q&A;
- filtering knowledge-heavy questions;
- building non-knowledge train/validation/test splits;
- distilling per-person style/policy skills from training Q&A;
- evaluating skill, memory, chronological, and method-selection baselines.

Large datasets, transcripts, model checkpoints, and prediction outputs are intentionally ignored by git. Keep them under `datasets/` locally.

## Main scripts

Data collection and cleaning:

- `scripts/collect_web_interviewsim.py`
- `scripts/collect_interviewsim_youtube.py`
- `scripts/collect_the_talks_interviews.py`
- `scripts/build_interviewsim_style_dataset.py`
- `scripts/create_clean_interviewsim_dataset.py`
- `scripts/create_canonical_clean_dataset.py`
- `scripts/create_strict_benchmark_datasets.py`

Knowledge filtering and benchmark extraction:

- `scripts/classify_qa_knowledge.py`
- `scripts/classify_qa_knowledge_batch.py`
- `scripts/extract_nonknowledge_qa_rules.py`
- `scripts/extract_interviewsim_qa.py`

Skill distillation and optimization:

- `scripts/distill_skill_from_qa.py`
- `scripts/distill_policy_skills_from_qa.py`
- `scripts/build_skill_optimization_variants.py`
- `scripts/optimize_policy_skills_reflexion.py`
- `scripts/build_deterministic_reflexion_addenda.py`

Evaluation and selection:

- `scripts/run_interviewsim_multiperson_eval.py`
- `scripts/run_skill_multiperson_eval_parallel.py`
- `scripts/run_chronological_variants_parallel.py`
- `scripts/select_method_candidates.py`
- `scripts/select_method_candidates_plus_anchored.py`
- `scripts/train_lightweight_selector.py`
- `scripts/train_stacked_selector.py`

Rollout and reward-model experiments:

- `scripts/run_skill_memory_answer_rollouts.py`
- `scripts/select_method_candidates_with_rollout.py`
- `scripts/train_qwen_pairwise_reward_lora.py`
- `scripts/train_qwen_pairwise_reward_cls_lora.py`
- `scripts/qwen_pairwise_embed_reranker.py`

## Notes

OpenRouter keys are loaded from a local key file path passed to scripts. Do not commit key files or generated datasets. The scripts only include regex-based key loading helpers, not actual keys.

For Qwen reward-model training, the pairwise data format is:

```json
{"prompt": "question + candidate A + candidate B", "completion": "A", "label": "A"}
```

The current server environment showed an NVIDIA driver/NVML mismatch, so Qwen LoRA and CUDA embedding experiments may require a clean GPU node.
