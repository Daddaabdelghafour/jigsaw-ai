# 005 — Evaluation and experiment protocol

## Objective

Define valid metrics and a fair comparison procedure for tile placement models, assignment losses, and candidate backbones.

## Scope

Defines validation/model-selection boundaries, held-out test procedure, metrics, assignment validity, qualitative review, and experiment records. It does not assert any model's performance.

## Functional requirements

1. Evaluate on source-image-disjoint validation and test splits from `003-dataset-pipeline.md`.
2. Use validation data for model/loss/hyperparameter selection. Keep the test split reserved until the configuration is selected; evaluate it only for final reporting.
3. Compare ConvNeXt-Tiny DINOv3, ResNet-18 A1, and ViT-Small DINOv3 using the same split manifest, puzzle-generation protocol, deterministic validation/test seeds, assignment inference, and metric definitions.
4. Report **tile accuracy**: correctly predicted destinations across tiles divided by total tiles, after the specified prediction/assignment procedure. State whether the metric uses constrained assignment; primary reporting must use the final one-to-one assignment.
5. Report **exact puzzle accuracy**: puzzles for which all nine input tiles are assigned to their correct destinations divided by evaluated puzzles.
6. Report **assignment validity**: proportion of outputs with exactly nine distinct input tiles and nine distinct destinations. For a correctly functioning constrained solver this should be 100%; still report it to detect pipeline/inference defects.
7. Optionally report per-tile top-k destination accuracy, explicitly noting that top-k is not a complete puzzle assignment metric.
8. Report a confusion matrix with true destination versus predicted destination under the documented aggregation convention.
9. Include qualitative reconstructed examples, including correct and incorrect puzzles where available, with source identity handled according to data-use/privacy policy.
10. For every comparison, record checkpoint, backbone and preprocessing, loss and parameters, split and seeds, training configuration, hardware/GPU, duration, metrics, and checkpoint reference.
11. Distinguish actual completed experiments from proposed experiments. Do not claim results, superiority, or successful training without run evidence.

## Inputs and outputs

**Inputs:** selected checkpoint, evaluation data/manifest, deterministic puzzle seed, assignment solver, label contract, and recorded run configuration.

**Outputs:** per-example predictions and assignments, aggregate metrics, confusion matrix, qualitative examples, and a reproducible experiment record.

For each puzzle: scores are `(9,9)` with rows as input tiles and columns as destinations; labels are `(9,)`; the solver returns a bijection. Batch shapes are `(B,9,9)` and `(B,9)`.

## Non-functional requirements

- Metrics are deterministic for deterministic model outputs, data, seeds, and assignment solver.
- Report sample counts and aggregation method, especially for per-tile vs per-puzzle metrics.
- Use the same assignment procedure for all compared systems.
- Do not tune against test metrics or choose examples only to imply performance.
- Preserve enough artifact links/identifiers to trace a report to the exact checkpoint and run.

## Acceptance criteria

- [ ] Metric unit tests recover known tile accuracy, exact puzzle accuracy, assignment validity, and confusion-matrix counts on synthetic examples.
- [ ] Duplicate assignment from independent row argmax is corrected or detected by the constrained inference path.
- [ ] A perfect synthetic reconstruction yields tile accuracy `1`, exact puzzle accuracy `1`, and valid assignment for every puzzle.
- [ ] A single misplacement in a puzzle lowers exact puzzle accuracy while the tile metric changes according to the number of affected tile destinations.
- [ ] Reports identify split manifest, seed, sample counts, checkpoint, and inference assignment method.
- [ ] Test data is not queried for selection/early stopping; its evaluation occurs only after configuration selection is recorded.
- [ ] A backbone comparison uses the same split/evaluation procedure and reports each run's actual hardware and duration.
- [ ] No absent run is represented as a result, and no superiority claim is made without comparable evidence.

## Edge cases

- Empty evaluation split or malformed targets.
- Scores contain ties, NaN, or infinity.
- The assignment solver returns malformed/non-bijective output or raises an error.
- Class imbalance makes raw accuracy alone misleading.
- A partial final batch changes aggregation if averaging batch means instead of example counts.
- Qualitative outputs include identifiable or restricted source data.

## Testing strategy

- Validate each metric against hand-calculated synthetic cases, including all-correct, one-tile-error, and duplicate-row-argmax cases.
- Test confusion-matrix orientation and counts with destination-coded examples.
- Test deterministic evaluation and invalid/non-finite score handling.
- Check report provenance and selection/test boundary in experiment workflow.
- Review a fixed sample of correct and incorrect reconstructions for qualitative reporting.

## Dependencies on other specifications

- Depends on `001-project-requirements.md` for task contract.
- Depends on `002-model-architecture.md` for score orientation and one-to-one inference.
- Depends on `003-dataset-pipeline.md` for source-disjoint splits and deterministic evaluation examples.
- Depends on `004-training-system.md` for checkpoints and run metadata.
- `006-colab-deployment.md` includes the evaluation/reporting notebook stage.

## Recommendations and open decisions

- Treat exact puzzle accuracy as the strict end-task measure and tile accuracy as a complementary measure.
- Decide before experiments whether to include unconstrained row-wise metrics as a diagnostic; do not substitute them for constrained primary reporting.
- Define confidence intervals or repeated-seed protocol if comparisons are close; no minimum dataset size or statistical claim is set here.
