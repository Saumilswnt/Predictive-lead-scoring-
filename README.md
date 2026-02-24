## Predictive Lead Scoring System

End-to-end demo project: synthetic data generation, ML pipeline (scikit-learn), and Streamlit dashboard with simple RBAC.

### Quickstart

1) Create and activate a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2) Generate synthetic dataset

```bash
python -m src.data_gen --n 3000 --out data/leads_synthetic.csv
```

3) Train the model

```bash
python -m src.ml_pipeline --data data/leads_synthetic.csv --out models
```

4) Run the dashboard

```bash
streamlit run app/dashboard.py
```

Open the browser link shown in the terminal. Use the sidebar to pick a role and filters.

Default dataset path in the app is pre-set to your file:

```
C:\Users\saumi\OneDrive\Documents\Saumils personal images\OneDrive\Desktop\Ai project\train.csv
```

You can change it in the sidebar if needed.

### RBAC

Roles: Admin, Sales Manager, Sales Representative

- Admin: can export and train
- Sales Manager: can export
- Sales Representative: view-only

### Notes

- Exports: CSV and Excel buttons are available if role permits.
- Filters: industry, region, score range, and priority.
- Model selection: automatically loads latest saved `.joblib` from `models/`.
- Data: stored in `data/leads_synthetic.csv` (regenerate anytime).

### Project Layout

```
lead_scoring/
  app/
    dashboard.py           # Streamlit app with RBAC, filters, export
  data/
    leads_synthetic.csv    # Generated dataset
  models/                  # Saved pipelines (.joblib)
  notebooks/
    demo_walkthrough.ipynb # End-to-end demo
  src/
    data_gen.py            # Synthetic data generator CLI
    ml_pipeline.py         # Preprocessing, training, scoring functions
  requirements.txt
  README.md
```


