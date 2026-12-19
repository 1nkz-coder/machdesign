# Contributing to machdesign

Thank you for your interest in improving machdesign.

## Development setup

```bash
git clone https://github.com/1nkz-coder/machdesign.git
cd machdesign
python -m pip install -e ".[dev]"
pytest
```

## Guidelines

- Work in SI units internally; accept pint quantities via `@accepts_quantities`.
- Every new function needs a test against an analytical result, an
  independent numerical check or a published worked example. Cite the source
  of any data or correlation in the docstring.
- Run `ruff check src tests examples` and `mypy src/machdesign` before
  opening a pull request.
- Add an entry to `CHANGELOG.md`.

## Reporting issues

Please include a minimal example, the expected result (with its source) and
the result machdesign gives.
