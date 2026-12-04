# Streamlit Dashboard

Start the dashboard with:

```bash
export PATH="$PWD/bin:$PATH"
make dashboard
```

The dashboard refreshes every three seconds and reads local prediction, drift-scenario, alert, and retraining artifacts. The Simulation Control page starts the scenario CLI and, for sudden drift, the retraining simulation. Stop terminates active subprocesses.

The dashboard remains fully usable without SAS. Live sections report an explicit empty state until the corresponding simulation scripts have generated artifacts.

## Deploy to Streamlit Community Cloud

1. Push this repository to GitHub.
2. In [Streamlit Community Cloud](https://share.streamlit.io/), select **Create app**, choose the repository and branch, and set the main file path to `dashboard/app.py`.
3. Deploy. Community Cloud installs dependencies from the repository's root `requirements.txt` and redeploys when the connected branch changes.

The app can start without credentials, but generated files under `data/raw/`, `data/processed/`, and `data/logs/` are excluded from Git. A new deployment therefore shows empty states, and simulation controls need the trained model and dataset files to work. Do not commit private transaction data or model artifacts; use persistent external storage for a populated deployment. Files written to the Community Cloud app filesystem should be treated as temporary.
