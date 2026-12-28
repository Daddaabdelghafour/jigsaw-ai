# 006 — Colab deployment and notebook orchestration

## Objective

Specify a Colab notebook that configures and orchestrates the project pipeline without embedding the application's implementation.

## Scope

Defines notebook sections, runtime modes, persistence, validation gates, and execution behavior. The notebook must call the planned project modules for data/model/training/evaluation behavior.

## Functional requirements

1. Organize the notebook into the following sections, in order:
   1. Runtime/install
   2. Drive
   3. Config/data validation
   4. Load model
   5. Smoke test
   6. Train
   7. Evaluate
   8. Visualize
   9. Export
2. Keep implementation in project modules; notebook cells configure, invoke, display, and orchestrate those modules.
3. Support `debug`, `smoke`, and `full` modes:
   - `debug`: validate configuration and a small data sample with bounded work; no full training.
   - `smoke`: run forward/loss/backward/update/checkpoint checks on a small batch.
   - `full`: run configured training, validation, final evaluation when authorized by the experiment-selection boundary, visualization, and export.
4. Report runtime/device/GPU and effective configuration rather than assuming fixed Colab resources.
5. Mount and validate Drive before using it for persistent data, checkpoints, logs, or exports. Fail with an actionable message if persistence is unavailable.
6. Validate source split disjointness, model identifier, model-specific preprocessing, label shapes/permutations, and output directory before training.
7. Persist configuration, run metadata, checkpoints, metrics, and exports to explicit Drive paths. Record local temporary paths separately if used.
8. Make training/evaluation actions explicit and display the active mode, selected checkpoint, split, and whether test evaluation is authorized before execution.
9. Allow resuming a prior compatible checkpoint and surface incompatibilities; do not silently restart or claim a resume.
10. Export model/checkpoint and the metadata needed to identify architecture, backbone, preprocessing, label convention, and license-verification status.
11. Provide links to official Colab and candidate-model references from `001-project-requirements.md`; do not assert current runtime or license availability without verification.

## Inputs and outputs

**Inputs:** user-selected mode/configuration; project modules; Drive paths; split manifest; checkpoint/model identifier; runtime resources.

**Outputs:** displayed validation/smoke/run status; persistent logs, checkpoints, evaluation reports, qualitative visualizations, and export artifacts.

Notebook-level tensor interfaces remain those specified in `002-model-architecture.md` and `003-dataset-pipeline.md`: input `(B,9,3,H,W)`, logits `(B,9,9)`, labels `(B,9)`.

## Non-functional requirements

- Re-running a notebook with the same config/seeds and data manifest must preserve reproducibility information.
- Runtime disconnect or resource change must not destroy the only copy of a checkpoint.
- Keep cells idempotent where practical; avoid duplicating data or overwriting a valuable checkpoint without an explicit policy.
- Keep notebook output concise enough to locate configuration, failures, metrics, and artifact paths.
- Do not place secrets or credentials in notebook source or outputs.

## Acceptance criteria

- [ ] Notebook contains all nine planned sections in the stated order.
- [ ] Notebook delegates behavior to modules and does not contain model/data/training implementation logic.
- [ ] `debug`, `smoke`, and `full` modes have distinct, documented execution boundaries.
- [ ] Smoke mode demonstrates forward, loss, backward, optimizer update, and persistent checkpoint save before full training.
- [ ] A validation failure prevents training and identifies the failing contract.
- [ ] A runtime without GPU reports the actual device and uses supported configuration or fails clearly.
- [ ] A mounted Drive path can be written and read back before long training starts.
- [ ] Resume verifies architecture/config compatibility and reports missing state.
- [ ] Test evaluation requires selected configuration and an explicit final-evaluation stage.
- [ ] Export includes model/checkpoint identification, preprocessing, label convention, run metadata, and license status without asserting unverified license terms.

## Edge cases

- Colab runtime disconnects, changes accelerator, or has insufficient memory.
- Drive mounting is denied, disconnected, read-only, or near capacity.
- Package installation fails or a model repository/checkpoint is unavailable.
- Notebook is rerun from the middle or cells execute out of order.
- Existing checkpoint conflicts with current configuration.
- Test evaluation is attempted before selection is recorded.
- Export is requested before license verification is complete.

## Testing strategy

- Execute in `debug` and `smoke` modes on a fresh runtime and verify bounded behavior and Drive persistence.
- Verify full mode's preflight checks block on split leakage, invalid labels, missing model/preprocessing configuration, or unwritable storage.
- Test resume using a compatible checkpoint and an intentionally incompatible configuration.
- Test graceful reporting under CPU-only and GPU runtimes where available.
- Review notebook cells to confirm orchestration-only responsibility and no embedded implementation.
- Validate final evaluation gate and export metadata on a completed, explicitly selected run.

## Dependencies on other specifications

- Depends on `001-project-requirements.md` for scope and task contract.
- Orchestrates `002-model-architecture.md`, `003-dataset-pipeline.md`, `004-training-system.md`, and `005-evaluation.md`.
- Does not supersede any module acceptance criteria; notebook success requires those contracts to hold.

## Recommendations and open decisions

- Verify actual Colab runtime capabilities, package installation strategy, storage quotas, and duration immediately before implementation/run; availability can change.
- Choose exact Drive directory layout and checkpoint overwrite/versioning policy before full training.
- Do not distribute exported checkpoints until each model/checkpoint license and provenance have been verified.

## References

- [Google Colab FAQ](https://research.google.com/colaboratory/faq.html)
- Candidate model and preprocessing references: see [001-project-requirements.md](001-project-requirements.md#references).
