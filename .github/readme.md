# .github — GitHub automation

Holds the GitHub Actions workflow definitions (and would hold issue/PR
templates). CI and deploy both live under `workflows/`.

## Files

### `workflows/` — workflow definitions
- **Use:** the GitHub Actions pipelines (see `workflows/readme.md`).
- **Why it's here:** GitHub Actions discovers `*.yml` files in `.github/workflows/`.
- **If missing:** no CI runs on push/PR and there is no manual deploy pipeline.
- **What it contributes:** the automation story of the repo — every commit is
  linted and tested, every PR gets a build gate, and a workflow_dispatch
  validates + builds the production images.
