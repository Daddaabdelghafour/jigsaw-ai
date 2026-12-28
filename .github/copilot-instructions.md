# Copilot instructions

Phase 1 is approved and Phase 2 implementation is authorized. Read `AGENTS.md` and the relevant `specs/` documents before working.

- Implement the application and tests against the specifications; keep the Colab notebook orchestration-only.
- Keep downloaded datasets, generated splits, run output, and checkpoints out of Git.
- Keep requirements distinct from recommendations and open decisions; do not present candidate defaults as user-approved or experimentally validated.
- Maintain the shared contract: nine tiles from one image; shuffled-input order; each label is the original row-major destination index `0..8`; logits are `(B,9,9)` with input-tile rows and destination columns.
- Split by source image before puzzle generation and keep test data reserved until model selection is complete.
- The user chose a local image folder and square-resize preprocessing before 3×3 tiling.
- Preserve attribution and review the Oxford-IIIT Pet dataset's stated CC BY-SA 4.0 terms; original image copyrights remain with their owners.
- Do not claim unrun experiment results, model superiority, checkpoint license terms, or current Colab availability.
- Verify checkpoint-specific preprocessing and licensing before implementation/distribution. Treat the license check as a pre-distribution gate.
