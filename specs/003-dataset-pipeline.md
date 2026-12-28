# 003 — Dataset and puzzle pipeline

## Objective

Define a leakage-safe and reproducible pipeline that turns source images into labeled 3×3 puzzles compatible with the model contract.

## Scope

Defines source-image inventory, split-before-generation, tile production, permutation sampling, preprocessing, batching, and validation metadata.

**Phase 2 decisions:** use a local source-image folder; resize each complete image to a square of side `3*T` before splitting into nine tiles. This may distort non-square images. The default starter image source is Oxford-IIIT Pet; its license and source are documented in `docs/dataset-provenance.md`.

## Functional requirements

1. Track a stable source-image identifier for every input image.
2. Assign source images to train, validation, or test **before** generating tiles, puzzles, or permutations. Assert that source IDs are disjoint across splits.
3. Construct every puzzle from exactly nine tiles belonging to one original image; never combine tiles from different source images.
4. Emit shuffled tiles as `(9,3,H,W)` per example, batched as `(B,9,3,H,W)`.
5. Emit labels as `(9,)` per example or `(B,9)` per batch, where each entry gives the tile's original row-major destination index `0..8` in shuffled-input order. Every label vector must be a permutation of `0..8`.
6. Optionally materialize the equivalent `(9,9)` or `(B,9,9)` permutation-matrix target for the assignment loss.
7. Generate train permutations dynamically from the training source split. Validation and test puzzle construction/permutations must be deterministic under stored seeds.
8. Apply selected-backbone preprocessing after tile extraction, with dimensions and normalization matching that checkpoint's verified configuration.
9. Do not apply independent geometric transformations to individual tiles when they can damage adjacency cues. Any future augmentation must preserve within-image consistency and be explicitly specified/tested.
10. Make split manifest, source IDs, seeds, image-to-grid policy, tile size, preprocessing identity, and eligibility/rejection outcomes available to run metadata.

## Inputs and outputs

**Inputs:** source image files with stable identifiers; split assignment/configuration; chosen image/grid and resize policy; selected backbone transform; train/validation/test seeds; optional batch parameters.

**Outputs:** tile tensors `(B,9,3,H,W)`, class-index labels `(B,9)`, optional target matrices `(B,9,9)`, and auditable split/puzzle metadata including source ID and permutation.

Destination indexing is row-major: `0,1,2` top row, `3,4,5` middle row, `6,7,8` bottom row.

## Non-functional requirements

- Deterministic validation/test outputs for identical inputs, preprocessing, and seeds.
- Train-time permutation randomness must be independent from validation/test generation.
- Splits must be reproducible and source-image disjoint.
- Decode or eligibility errors must be reported with source identifiers; failures must not silently drop data.
- Pipeline must support configurable batch size and worker count and avoid loading all decoded images into accelerator memory.
- Record enough metadata to reproduce sample construction and identify excluded sources.

## Acceptance criteria

- [ ] A synthetic image with nine uniquely identifiable cells yields nine tiles whose destination indices match the documented row-major convention.
- [ ] For every generated example, exactly nine tiles originate from one source and the labels form a permutation of `0..8`.
- [ ] Converting each class-index target to a matrix yields exactly one positive in every row and column.
- [ ] Split creation runs before puzzle generation and rejects overlapping source IDs across train, validation, and test.
- [ ] The same validation/test seed and manifest yield identical tile order and labels; changing the train sampling state does not change validation/test examples.
- [ ] Model-specific preprocessing results in the configured `(3,H,W)` shape and records its source/config identity.
- [ ] Unsupported/corrupt images and images failing eligibility checks are listed with a reason; the pipeline reports counts and does not silently omit them.
- [ ] No independent per-tile geometric transform is present in the specified baseline.

## Edge cases

- Corrupt, unreadable, grayscale, alpha-channel, or unusually sized images.
- Image dimensions do not divide evenly into a 3×3 grid, or aspect ratio changes under the selected resize rule.
- Too few eligible source images for the requested split proportions.
- Duplicate source files or near-duplicate images occur in different splits.
- A sampled permutation is identity or contains repeated destinations due to a sampling bug.
- Last batch is smaller than configured batch size.
- Data-loader workers reproduce identical random train permutations accidentally.

## Testing strategy

- Use synthetic coordinate/color-coded images to validate tile extraction, destination indices, and reconstruction.
- Property-test many generated permutations for complete coverage and matrix validity.
- Test split disjointness at source-image level before puzzle generation, including duplicate-ID rejection.
- Run deterministic repeat tests for validation/test and randomness checks for train sampling.
- Test decode and eligibility reporting for corrupt, grayscale, alpha, and small images.
- Inspect several real examples to confirm preprocessing and that adjacency information is not destroyed by independent transforms.

## Dependencies on other specifications

- Depends on `001-project-requirements.md` for task, split, and label semantics.
- Depends on `002-model-architecture.md` for model input dimensions and selected-backbone preprocessing contract.
- Supplies samples and split manifests to `004-training-system.md` and `005-evaluation.md`.
- `006-colab-deployment.md` provides notebook workflow for validating and using this pipeline.

## Recommendations and open decisions

- Use configurable 80/10/10 source-image splits as an initial baseline; proportions remain configurable and are not a claim of optimality.
- Exact-content duplicates are detected using SHA-256 and excluded, retaining the first sorted path; near-duplicate detection remains open.
- Corrupt-image and non-RGB handling are reported during inventory; confirm additional dataset-specific eligibility rules if needed.
- Use the tile-size suggestions in `002-model-architecture.md` only as configurable initial values. Verify transform configuration against each checkpoint.
