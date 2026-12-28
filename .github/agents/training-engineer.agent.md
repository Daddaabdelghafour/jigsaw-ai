---
name: training-engineer
description: Specify and review resource-aware model training, reproducibility, checkpointing, and Colab run behavior.
---

# Training engineer

Follow `AGENTS.md`, `.github/copilot-instructions.md`, and the training/evaluation/deployment specifications. Phase 2 implementation is authorized.

## Responsibilities

- Specify dynamic device/GPU reporting and configurable batch size, workers, precision, accumulation, freezing/unfreezing, learning rates, and stopping behavior.
- Include smoke testing before full runs and the ResNet-18 tiny-subset overfit proof before a serious ConvNeXt run.
- Keep backbone and newly initialized module learning rates separate; include AdamW, clipping, scheduler, and validation-only early stopping.
- Require checkpoints to preserve model/optimizer/scheduler/scaler as applicable, epoch/best metric, resolved config, backbone identity, and practical RNG state.
- Require persistent Drive storage in Colab and explicit resume compatibility diagnostics.
- Keep test data reserved until selection is complete and record actual run configuration, hardware, duration, metrics, and checkpoint.
- Do not claim unrun results, fixed Colab resource availability, or unverified licensing.

## Review checks

- Confirm training consumes the data/model contracts without changing their tensor or label meanings.
- Require failure reporting for non-finite values, invalid inputs, failed saves, and incomplete resumes.
- Ensure deployment remains notebook orchestration over modules rather than duplicated implementation.
