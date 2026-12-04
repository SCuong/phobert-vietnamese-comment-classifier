# Vietnamese Comment Classification with PhoBERT

This project classifies Vietnamese comments as positive, negative, neutral or toxic. It includes an experiment pipeline that compares PhoBERT with TF-IDF and logistic regression, and a web app for inspecting CSV files and running local inference.

![Local batch view showing four invented comments and actual outputs from a generated checkpoint](docs/demo.jpg)

The browser demo uses a small RoBERTa-shaped checkpoint trained on examples written for this repository. It runs the same segmentation, inference and HTTP paths used by the research pipeline. Its labels and confidence scores illustrate the interface.

## Run the demo

Use Python 3.11 and Node 24. In the first terminal, create and activate a virtual environment, install the CPU dependencies, generate a checkpoint and start the API.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m src.demo
export PHOBERT_MODEL_DIR=artifacts/runs/demo/run/model/phobert_best
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

On Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1` and set `$env:PHOBERT_MODEL_DIR = 'artifacts/runs/demo/run/model/phobert_best'`. In the second terminal, start the frontend.

```bash
cd frontend
npm ci
npm run dev
```

Open [localhost:5173](http://127.0.0.1:5173) and try a single comment or download the invented example CSV from the Batch view. After dependency installation, the demo and model generation run offline. Use `python -m src.demo --output artifacts/runs/demo-2` for a separate generated checkpoint.

## Architecture

```mermaid
flowchart LR
  A[React and TypeScript] --> B[FastAPI]
  B --> C[Request and CSV validation]
  C --> D[PyVi segmentation]
  D --> E[Local checkpoint]
  F[Authorized labeled CSV] --> G[Group and lexical overlap checks]
  G --> H[TF-IDF baseline and PhoBERT training]
  H --> I[Held-out aggregate metrics]
```

CSV inspection works without weights. Prediction limits are enforced before parsing, and results from uploaded text carry no-store cache headers. The experiment selects a checkpoint on validation macro F1 and writes aggregate test metrics to a separate run directory.

## Research evidence

| Archived experiment | Macro F1 | Accuracy |
| --- | ---: | ---: |
| TF-IDF + logistic regression | 0.7806 | 78.08% |
| PhoBERT | 0.8228 | 82.81% |

These figures come from a historical grouped test split of 739 comments. The source-only version verifies the saved aggregate arithmetic. A new real-data evaluation of this pipeline still requires a corpus with the same four-label policy and authorized access. Mixing sentiment and toxicity in one label makes sarcasm and comments with multiple signals hard to classify. The interface is intended for local research, with human review for any moderation decision.

## Tests and reproduction

Run `python -m unittest discover -s tests -v`. From `frontend`, run `npm test` and `npm run build`. [CI](.github/workflows/verify.yml) also generates an offline checkpoint and tests inference. See the [reproduction guide and model card](docs/REPRODUCIBILITY.md), [dataset requirements](data/README.md) and [third-party notices](THIRD_PARTY_NOTICES.md).
