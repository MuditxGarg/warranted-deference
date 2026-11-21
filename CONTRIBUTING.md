# Contributing

## Workflow

1. Pick an issue and assign it to yourself.
2. Create a branch named after the area and the task, for example `data/triviaqa-nq` or
   `train/grouped-sampler`.
3. Open a pull request that references the issue (`Closes #6`). Every pull request needs one review
   before it is merged into `main`.

## Before pushing

```bash
ruff format src tests scripts
ruff check src tests scripts
pytest -q
```

CI runs the same checks on every pull request.

## Code style

- Formatting and linting are handled by ruff, configured in `pyproject.toml` (line length 110).
- Keep comments short, and explain *why* rather than *what*.
- Library code goes in `src/wdo/`. Command-line entry points go in `scripts/`.
- New logic comes with unit tests that run without a GPU.

## Documentation

- **Experiments:** every run that produces results gets a log in `docs/experiments/`, following the
  template there. Record the commit, the command and the hardware.
- **Design changes:** any design choice that affects data, rewards, training or evaluation is added
  to `docs/decisions.md`, marked *Proposed* until the team agrees.
- **Data and results:** generated data and raw results stay out of git. Commit only small summary
  tables.
