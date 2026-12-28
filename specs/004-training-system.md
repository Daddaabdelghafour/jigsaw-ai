# 004 — Training system

## Objective

Specify a configurable, reproducible training loop that can validate the pipeline on constrained Colab resources and save resumable checkpoints.

## Scope

Defines device/resource reporting, smoke tests, optimization configuration, staged fine-tuning, checkpoint/resume content, and run metadata. Model and dataset implementation details are in `002` and `003`.

## Functional requirements

1. Report available device, GPU name/capability when applicable, memory information when available, and effective precision mode at runtime. Do not assume a particular Colab GPU or quota.
2. Expose configurable batch size, data-loader workers, gradient accumulation, precision, epochs/steps, checkpoint interval, and output path.
3. Run a small data/model/forward/loss/backward/update smoke test before a full run. Fail explicitly on shape mismatch, invalid labels, non-finite loss/gradients, or inability to save a checkpoint.
4. Support staged training: freeze the backbone for an initial head/projection/Transformer phase, then optionally unfreeze gradually. Expose and record the selected stages; do not make a particular freeze schedule mandatory.
5. Use separate configurable learning rates for backbone and newly initialized head/projection/Transformer parameters.
6. Use AdamW, gradient clipping, a configurable learning-rate scheduler, and validation-based early stopping. Record optimizer, clipping threshold, scheduler, and early-stopping parameters.
7. Support mixed precision and a gradient scaler where relevant to the selected device/dtype. Support gradient accumulation so effective batch size can be adjusted without assuming accelerator memory.
8. Support both losses from `002-model-architecture.md` as explicit configuration choices; record all loss-specific parameters.
9. Save checkpoints under a persistent Drive path in Colab, not only ephemeral runtime storage.
10. A resumable checkpoint contains model, optimizer, scheduler, scaler when used, epoch/step, best validation metric/state, resolved configuration, backbone/checkpoint identity, and practical RNG state for Python, NumPy, framework CPU and accelerator generators when available.
11. Resume restores compatible saved state and reports incompatible/missing state. Do not silently claim an exact resume if RNG or optimizer state could not be restored.
12. Record run ID, timestamps/duration, split-manifest identity, seeds, device/GPU, effective batch/accumulation, precision, backbone and preprocessing, loss, optimizer/scheduler, validation metrics, and checkpoint path.

## Inputs and outputs

**Inputs:** model and loss configuration; train/validation loaders; seed; device/resource policy; checkpoint/Drive destination; stopping and optimization parameters.

**Outputs:** updated model state; periodic and best-validation checkpoints; structured run metadata; per-epoch training/validation metrics; explicit smoke-test and resume outcomes.

## Non-functional requirements

- A run must fail visibly rather than report success after an incomplete save, invalid batch, or non-finite training state.
- Defaults must not require a fixed GPU, batch size, or runtime duration.
- Checkpoint writes should be robust to interruption (e.g. write temporary artifact and replace final file where supported).
- Validation decisions use validation data only; test data is not used for early stopping.
- A tiny-subset overfit check is required as a pipeline proof, not as evidence of generalization.

## Acceptance criteria

- [ ] Runtime report reflects the actual selected device/GPU when available and accurately notes unavailable properties.
- [ ] Smoke test performs forward, loss, backward, optimizer update, and checkpoint save before full training can be started.
- [ ] Configuration can lower memory use through batch size, accumulation, precision, and freezing controls without code edits.
- [ ] Trainable parameter groups have distinct configurable backbone and non-backbone learning rates.
- [ ] Checkpoint round-trip restores model and optimizer/scheduler/scaler state as applicable, epoch/best metric/config, and available RNG state.
- [ ] A deliberately invalid shape, target, or non-finite loss fails with an actionable diagnostic.
- [ ] Training can be interrupted and resumed from the persistent checkpoint location without presenting missing state as restored.
- [ ] Early stopping is driven by the configured validation metric; test metrics do not affect it.
- [ ] The ResNet-18 tiny-subset overfit proof and subsequent serious ConvNeXt run are separate recorded runs with their configuration and outcomes.

## Edge cases

- No accelerator is available, GPU memory is insufficient, or resource allocation changes during a session.
- Final incomplete batch with accumulation not divisible by its size.
- AMP/scaler is unsupported or produces overflow/non-finite values.
- Drive is not mounted, path is not writable, or storage fills during checkpoint save.
- Interrupted checkpoint save leaves a partial artifact.
- Resume config differs in architecture, loss, or data split from the checkpoint.
- Gradual unfreezing changes optimizer parameter groups.
- Early-stopping metric is absent, invalid, or has ties.

## Testing strategy

- Run the smoke test on CPU and available accelerator modes; verify explicit reporting when accelerator is unavailable.
- Test accumulation against equivalent effective-batch update behavior on a controlled tiny model within numerical tolerance.
- Test freeze/unfreeze parameter-group membership and learning-rate assignment.
- Test checkpoint round-trip, interruption-safe save behavior, and incompatible-resume diagnostics.
- Train a tiny subset to overfit as a pipeline proof; document the scope and do not infer generalization.
- Exercise low-memory settings and non-finite failure paths.

## Dependencies on other specifications

- Depends on `001-project-requirements.md` for task and quality constraints.
- Depends on `002-model-architecture.md` for model/loss interfaces and `003-dataset-pipeline.md` for batches/splits.
- Produces checkpoints and run metadata consumed by `005-evaluation.md`.
- `006-colab-deployment.md` specifies how the training system is orchestrated in Colab.

## Recommendations and open decisions

- Establish a short ResNet-18 baseline and tiny-subset overfit proof before committing substantial GPU time to ConvNeXt-Tiny.
- Use a persistent Drive checkpoint path and save periodically as well as on best validation result.
- Select concrete learning rates, schedules, freeze durations, early-stopping metric/patience, and run limits only after smoke testing and resource reporting.
