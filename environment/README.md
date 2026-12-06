# Environment captures

`pyproject.toml` and `uv.lock` live at repository root because that is the native project
boundary used by `uv`, build backends, editors, and pre-commit (DEC-001).

This directory is reserved for immutable, per-run environment captures such as `uv pip freeze`,
accelerator details, platform information, and hashes. Generated captures belong in `captures/`
and are ignored by Git; each run registry row should reference its capture.
