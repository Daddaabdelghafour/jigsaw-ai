# 001 — Project requirements

## Objective

Define an implementable, testable system that reconstructs a 3×3 image jigsaw puzzle from nine tiles cut from one source image and supplied in shuffled order.

## Scope

**In scope:** puzzle and label conventions, system boundary, user-visible behavior, quality and operational constraints, validation gates, and the dependency order for the specifications.

**Out of scope for Phase 1:** source code, tests, notebooks, configuration files, dependency manifests, data, trained weights, and experiment results. These specifications do not authorize implementation; Phase 2 starts only after review and approval.

## Functional requirements

1. A puzzle consists of exactly nine tiles derived from one original image.
2. The model receives the nine tiles in shuffled-input order and predicts each tile's original destination cell.
3. Cell indices are row-major: top-left is `0`, then left-to-right across each row, ending with bottom-right `8`.
4. The label vector has shape `(9,)`; `labels[i]` is the original destination index `0..8` for input tile `i`. Every destination occurs exactly once. Equivalently, `Y[i, j] = 1` iff input tile `i` belongs in destination `j`; `Y` is a 9×9 permutation matrix.
5. Inference returns a complete arrangement with exactly one tile assigned to each destination. Raw per-tile scores may be ambiguous and must be converted to a one-to-one assignment.
6. Preserve source-image identity through dataset preparation so split membership is determined before any puzzles or permutations are generated.
7. Support comparing the approved candidate backbones and the two assignment-loss strategies described in the dependent specifications. Do not claim a best model or successful experiment without recorded runs.
8. The Colab notebook is an orchestration interface for the planned modules, not a place to implement the application.

## Non-functional requirements

- **Correctness:** labels, input ordering, output destinations, and rendered results follow the conventions above.
- **Leakage control:** no source image may appear in more than one of train, validation, or test.
- **Reproducibility:** record effective configuration, random seeds, model/checkpoint identity, preprocessing, device/GPU, run duration, metrics, and checkpoint location.
- **Resource awareness:** batch size, worker count, precision, accumulation, freezing, and training duration must be configurable for variable Colab resources.
- **Numerical reliability:** assignment-loss calculations must remain finite for supported input ranges and precision modes.
- **Maintainability:** separate model, data, training, evaluation, and notebook orchestration concerns; keep backbone feature dimensions discovered rather than hardcoded.
- **Provenance:** record model-card/checkpoint provenance and license verification status. License verification is a pre-distribution gate; no license terms are assumed here.

## Inputs and outputs

| Boundary | Inputs | Outputs |
|---|---|---|
| Puzzle model | Batched tiles `(B,9,3,H,W)` in shuffled-input order | Raw scores/logits `(B,9,9)`; row `i` scores the nine destinations for input tile `i` |
| Dataset pipeline | Source image collection, source-image split assignments, preprocessing and seed/configuration | Puzzle batches, destination labels `(B,9)`, optional permutation targets `(B,9,9)`, and split/provenance metadata |
| Inference assembly | One puzzle's tiles and score matrix `(9,9)` | Destination-to-input-tile assignment, then a reconstructed 3×3 image |
| Training/evaluation | Dataset splits and model/training configuration | Checkpoints, run metadata, metrics, and qualitative examples |

`B` is batch size; `H` and `W` are tile height and width; `F` and `D` are backbone feature width and Transformer width, respectively, and are not interchangeable. `F` is discovered from the selected backbone. `D` is configured by the puzzle model.

## Acceptance criteria

- [ ] A written interface or implementation test can distinguish input-tile order from destination order without ambiguity.
- [ ] For every valid label vector, the values are exactly a permutation of `0..8`; its matrix representation has one `1` in every row and column.
- [ ] Inference's assignment contains each input tile once and each destination once, including when independent row-wise argmax would duplicate a destination.
- [ ] Dataset split validation rejects any source-image overlap across splits before puzzle generation.
- [ ] The evaluation report identifies the exact held-out test split and does not use it to select a model or hyperparameter.
- [ ] No document or report presents unrun experiments, unverified license terms, or unverified Colab availability as facts.
- [ ] Phase 1 contains only the requested specifications and project instruction/agent Markdown documents; no application implementation artifacts are introduced.

## Edge cases

- A tile-level score matrix has tied or near-tied candidates.
- Independent row-wise argmax maps multiple tiles to one cell.
- A puzzle has malformed labels, duplicate destinations, missing tiles, or fewer/more than nine tiles.
- An image cannot be decoded, is too small, has an unsupported channel count, or cannot be split under the selected image-to-grid policy.
- A source image has duplicate copies or near-duplicate variants across the source collection; the policy for identifying such duplicates remains an open data-governance decision.
- A run is interrupted during checkpoint writing or resource allocation changes between Colab sessions.
- A candidate checkpoint's preprocessing or feature interface differs from assumptions.

## Testing strategy

- Unit-level checks: label/index conversion, permutation-matrix validity, one-to-one assignment, and output shape contracts.
- Data checks: image decode/eligibility, exact nine-tile construction, deterministic validation/test generation, and source-image split disjointness.
- Model checks: shape propagation, finite outputs, and permutation-equivariance test specified in `002-model-architecture.md`.
- Training checks: smoke test, tiny-subset overfit proof, checkpoint save/resume, and configuration capture.
- Evaluation checks: metric calculations on known synthetic assignments and confirmation that test data remains reserved until model selection is complete.
- End-to-end acceptance: reconstruct known synthetic grids and inspect qualitative examples without treating them as generalization evidence.

## Dependencies on other specifications

Dependency order:

1. `001-project-requirements.md` — shared terminology, task definition, and interfaces.
2. `002-model-architecture.md` — consumes the task contract; defines model, losses, and assignment inference.
3. `003-dataset-pipeline.md` — consumes the task and model tensor/label contracts; defines split and sample construction.
4. `004-training-system.md` — consumes model and data contracts; defines optimization and checkpoint behavior.
5. `005-evaluation.md` — consumes model, data, and training outputs; defines selection and reporting.
6. `006-colab-deployment.md` — orchestrates the preceding specifications and their acceptance checks.

All six depend on the task and labeling contract in this document. The sequence is a dependency chain, not a requirement to build each item as a separate package.

## Recommendations and open decisions

- **Recommended first proof:** use the ResNet-18 A1 baseline and a tiny subset to verify the data/model/training path and demonstrate overfitting before a serious ConvNeXt-Tiny run.
- **Recommended comparison:** compare ResNet-18 A1, ConvNeXt-Tiny DINOv3, and ViT-Small DINOv3 with the same source-image splits and evaluation procedure.
- **Open:** confirm exact image resizing/cropping and grid-boundary policy, source-image duplicate policy, dataset source/size, final tile size per backbone, and resource-specific run limits before implementation.
- **Open:** choose a primary loss only after comparable validation experiments; retain test data for the final selected configuration.
- **Open:** verify each checkpoint's current model-card preprocessing and licensing before distribution.

## References

- [timm ResNet-18 A1 model card](https://huggingface.co/timm/resnet18.a1_in1k)
- [timm ConvNeXt-Tiny DINOv3 model card](https://huggingface.co/timm/convnext_tiny.dinov3_lvd1689m)
- [timm ViT-Small DINOv3 model card](https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m)
- [timm ConvNeXt documentation](https://huggingface.co/docs/timm/en/models/convnext)
- [Google Colab FAQ](https://research.google.com/colaboratory/faq.html)

References are provided for later verification; this specification does not claim their current contents, licenses, or service availability have been checked.
