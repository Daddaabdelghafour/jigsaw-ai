# 002 — Model architecture and assignment

## Objective

Specify a permutation-equivariant tile-set model that emits per-tile destination scores and supports globally valid puzzle assembly.

## Scope

Defines the backbone interface, feature projection, Transformer encoder, prediction head, loss alternatives, and assignment inference. Dataset creation, optimizer details, and experiment conclusions are defined elsewhere.

## Functional requirements

1. Accept tiles as `(B,9,3,H,W)` in shuffled-input order.
2. Flatten tiles in batch-major order to `(B*9,3,H,W)` and pass all tiles through one shared `timm` visual backbone.
3. Obtain one pooled feature vector per tile, yielding `(B*9,F)`, and reshape to `(B,9,F)`.
4. Project each feature to the configured model width, yielding `(B,9,D)`.
5. Process the tile set with a standard batch-first Transformer encoder; its output is `(B,9,D)`.
6. Apply a shared per-tile linear prediction head to produce raw logits `(B,9,9)`. The last axis represents destination indices `0..8`; do not apply a softmax in the head.
7. Do not add input-order positional embeddings. The operation must be permutation-equivariant over the nine input tiles: permuting input tiles permutes the corresponding output rows by the same permutation, without changing destination-column meanings.
8. Convert each score matrix to a one-to-one assignment at inference, maximizing total score across the nine selected tile-destination pairs. SciPy linear assignment is the suggested implementation; it is not a mandated dependency.
9. Keep row-wise cross-entropy and differentiable Sinkhorn/doubly-stochastic assignment loss as separately configurable experimental strategies. Targets follow the one-hot permutation-matrix convention in `001-project-requirements.md`.
10. Do not hardcode `F`. Inspect backbone metadata or a forward output to establish pooled feature shape and verify the feature-extraction path for every selected model.
11. Apply preprocessing/normalization that matches the selected pretrained checkpoint. Inspect the checkpoint's model-card/configuration instead of assuming all candidate backbones share preprocessing.

## Backbone candidates and initial settings

| Role | Model identifier | Initial tile-size suggestion | Status |
|---|---|---:|---|
| Default main candidate | `hf-hub:timm/convnext_tiny.dinov3_lvd1689m` | 224 | Suggested baseline; verify model-card preprocessing and practical compatibility |
| Lightweight baseline | `resnet18.a1_in1k` | 224 | Baseline for pipeline proof and resource comparison |
| Experimental comparison | `hf-hub:timm/vit_small_patch16_dinov3.lvd1689m` | 256 | Suggested comparison; verify model-card preprocessing and practical compatibility |

The tile sizes are configurable initial suggestions, not verified compatibility or quality claims. Record the resolved size and checkpoint-specific transform configuration in each run.

Initial Transformer settings: `D=256`, `heads=8`, `layers=2`, feed-forward width `512`, and dropout `0.1`. These are configurable starting values, not evidence of optimality. Check that `D` is divisible by the number of heads.

## Inputs and outputs

| Stage | Shape | Meaning |
|---|---|---|
| Input | `(B,9,3,H,W)` | RGB tiles in shuffled-input order |
| Backbone input | `(B*9,3,H,W)` | Same tiles flattened for shared backbone |
| Pooled backbone output | `(B*9,F)` | `F` discovered from model metadata/forward output |
| Reshaped features | `(B,9,F)` | One feature vector per input tile |
| Projected features | `(B,9,D)` | Transformer width |
| Encoder output | `(B,9,D)` | Contextualized tile features |
| Prediction | `(B,9,9)` | Raw tile-to-destination logits/scores |
| Class-index targets | `(B,9)` | Destination index for each input tile |
| Matrix targets | `(B,9,9)` | Permutation matrix, one `1` in each row and column |
| Assembled assignment | `(B,9)` or equivalent pairs | Unique input-tile index for each destination, or inverse mapping as explicitly named |

Implementations must name the assignment orientation explicitly. Model output rows always index input tiles and columns always index destinations. Rendering needs destination-to-input-tile lookup; invert the selected pairs when necessary.

## Loss specifications

### Row-wise cross-entropy

- Apply cross-entropy independently over destination logits for each tile; target is `(B,9)` with class `labels[b,i]`.
- Aggregate over the nine tiles and batch using a documented reduction.
- This objective does not itself enforce unique destination predictions during training. Global one-to-one inference remains mandatory.

### Sinkhorn/doubly-stochastic assignment loss

- Use logits/scores and the target permutation matrix `(B,9,9)` to produce a differentiable approximate assignment.
- Document score scaling/temperature, iteration count, normalization axes, loss definition, and reduction in the run configuration.
- Use numerically stable normalization (e.g. log-domain alternating row/column normalization), with a finite-value check and explicit handling of extreme logits.
- Keep the strategy configurable and compare it under the same split, backbone protocol, and evaluation procedure as row-wise cross-entropy.
- Do not describe the approximate training assignment as a hard permutation; exact one-to-one assignment is enforced for inference.

## Non-functional requirements

- Preserve gradient flow through the backbone when unfrozen and through the projection, encoder, and head.
- Make backbone feature extraction explicit and testable; reject incompatible output structures with a clear error rather than silently selecting an arbitrary tensor.
- Keep model initialization deterministic under the configured seed where supported.
- Keep parameter counts and selected backbone/preprocessing identifiers available for experiment metadata.

## Acceptance criteria

- [ ] For each candidate backbone, a shape test confirms the pooled feature is `(B*9,F)` and discovers `F` rather than assuming a fixed width.
- [ ] A forward pass with valid input returns finite raw scores of shape `(B,9,9)`.
- [ ] The model has no input-order positional embedding.
- [ ] With dropout disabled/eval mode, permuting the input tile axis by any tested permutation `p` permutes output rows by `p` while destination columns remain unchanged, within documented floating-point tolerance.
- [ ] Backpropagation produces finite gradients for trainable components under each supported loss strategy.
- [ ] Sinkhorn output and loss remain finite for test inputs with large-magnitude scores, and the approximate matrix approaches row/column sums of one as configured iterations increase on a controlled example.
- [ ] Hungarian/linear assignment inference selects nine unique tile-destination pairs and maximizes total score on a small exhaustive reference case.
- [ ] Reordered known tiles produce the expected destination mapping after assignment inversion and rendering.

## Edge cases

- Backbone returns a feature map, tuple, or dictionary instead of the expected pooled feature; extraction must follow an explicit supported interface.
- Backbone feature metadata disagrees with actual forward output.
- Tile dimensions conflict with a checkpoint transform or ViT patch-size constraint.
- `D` is not divisible by head count, batch size is one, or a score matrix has ties.
- Mixed precision produces non-finite Sinkhorn values; computation must apply stable precision handling or surface a clear failure.
- A training prediction has duplicate row argmax destinations; this is permitted before constrained inference and must not be mistaken for a valid assembled puzzle.

## Testing strategy

- Run shape and finiteness tests for all three candidate identifiers using practical small batches.
- Test equivariance with multiple input permutations and eval-mode dropout disabled.
- Test target validation and both losses on identity, non-identity, invalid, and extreme-score cases.
- Compare assignment inference against exhaustive enumeration on small known score matrices and verify output orientation.
- Test checkpoint-specific transforms and actual backbone outputs once model cards/configs are inspected during implementation.

## Dependencies on other specifications

- Depends on `001-project-requirements.md` for task, index, label, and output conventions.
- Supplies tensor contracts and assignment semantics to `003-dataset-pipeline.md`, `004-training-system.md`, and `005-evaluation.md`.
- `006-colab-deployment.md` orchestrates this model and its smoke tests.

## Recommendations and open decisions

- Keep the initial Transformer settings and tile-size suggestions configurable until smoke tests and checkpoint-specific preprocessing verification.
- Choose a primary loss only after comparable validation runs; preserve both as experimental options until selection.
- Verify model-card license/provenance for each candidate before distribution. The references in `001-project-requirements.md` are not license determinations.
