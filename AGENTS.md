# Repository Guidelines

## Project Structure & Module Organization

`src/` contains the NLP pipeline: preprocessing, dataset preparation, baseline models, transformer training and prediction, loss functions, and metrics. `app/` holds the Streamlit demo and highlighting helpers. Model thresholds and class weights live in `configs/`; raw and processed CSVs and language dictionaries live under `data/`. `notebooks/` contains exploratory and training notebooks, `assets/` stores charts and analysis outputs, and `project-docs/` contains architecture, setup, and workflow notes. Large trained weights are intentionally excluded from Git; keep them in the documented external storage location.

## Build, Test, and Development Commands

Create a Python 3.9–3.11 environment and install dependencies:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run these from the repository root:

- `python src/preprocessing.py` — exercise text preprocessing.
- `python src/baseline_ml.py` — train/evaluate the TF-IDF baseline.
- `python src/train_bilstm.py` — train/evaluate the BiLSTM baseline.
- `streamlit run app/app.py` — start the interactive demo.

Training commands may require substantial compute and the datasets/checkpoints described in project docs.

## Coding Style & Naming Conventions

Follow existing Python conventions: four-space indentation, `snake_case` for modules, functions, and variables, and `PascalCase` for classes. Keep data and model paths consistent with the existing `data/`, `configs/`, and `src/` layout. Preserve UTF-8 Vietnamese text and normalize input as the preprocessing pipeline expects. No formatter or linter is configured; keep changes focused and readable.

## Testing Guidelines

There is no dedicated automated test suite or coverage requirement currently. For changes to preprocessing or modeling, run the relevant `src/` script on an available sample or validation data. For UI changes, launch Streamlit and verify the prediction flow and rendered highlights. Avoid committing generated checkpoints or large data artifacts.

## Commit & Pull Request Guidelines

Recent history includes Conventional Commit-style subjects such as `feat(data): ...`, `fix(app): ...`, and `chore(assets): ...`, alongside broader messages. Prefer the `<type>(<area>): <imperative summary>` pattern. Pull requests should explain the change and its motivation, list validation performed, link related issues or task notes, and include screenshots for visible demo changes. Call out dataset, configuration, or model artifact changes explicitly.

## Data & Configuration Notes

Do not commit secrets or large trained weights. Keep threshold and class-weight updates in `configs/`, and document any changes to label mappings or dataset splits because they affect reported evaluation results.
