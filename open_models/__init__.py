"""DOOM_SCAN open-source model orchestration, flywheel logging & agent distillation package."""

from __future__ import annotations

from open_models.distill_pipeline import (
    build_distillation_dataset,
    run_distillation_episode,
)
from open_models.flywheel_logger import (
    DEFAULT_FLYWHEEL_PATH,
    VALID_ACTORS,
    VALID_FEEDBACK,
    append_trajectory_record,
    build_trajectory_record,
    execute_with_trajectory_log,
    export_qlora_sft_dpo_from_flywheel,
    load_trajectory_records,
    log_trajectory,
    update_trajectory_feedback,
)
from open_models.prompts import (
    AGENT_TOOL_SCHEMAS,
    DEFAULT_ANCHOR_PRIORS_SUMMARY,
    PROMPT_TEMPLATES,
    list_prompt_templates,
    render_prompt,
)
from open_models.runners import (
    MODEL_ALIASES,
    MODEL_REGISTRY,
    call_open_model,
    inspect_open_model_outputs,
)

__all__ = [
    "AGENT_TOOL_SCHEMAS",
    "DEFAULT_ANCHOR_PRIORS_SUMMARY",
    "DEFAULT_FLYWHEEL_PATH",
    "MODEL_ALIASES",
    "MODEL_REGISTRY",
    "PROMPT_TEMPLATES",
    "VALID_ACTORS",
    "VALID_FEEDBACK",
    "append_trajectory_record",
    "build_distillation_dataset",
    "build_trajectory_record",
    "call_open_model",
    "execute_with_trajectory_log",
    "export_qlora_sft_dpo_from_flywheel",
    "inspect_open_model_outputs",
    "list_prompt_templates",
    "load_trajectory_records",
    "log_trajectory",
    "render_prompt",
    "run_distillation_episode",
    "update_trajectory_feedback",
]
