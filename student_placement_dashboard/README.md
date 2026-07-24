# 🎓 Student Placement Prediction Dashboard

A complete, end-to-end ML project: synthetic data generation → preprocessing →
Random Forest training → an interactive Streamlit dashboard with prediction,
feature importance, confusion matrix, and downloadable results.

## ⚠️ Honesty note on the data

The dataset is **synthetically generated** (`src/generate_data.py`). The
accuracy/AUC you'll see (~66% accuracy, ~0.63 AUC) reflect how much signal
I deliberately mixed with noise when generating labels — they are **not** a
claim about real hiring outcomes. Swap in a real dataset with the same
column schema (see below) before drawing real conclusions. A demo that reports
95%+ accuracy on fabricated data would be lying to you by omission — this one
doesn't.

## 📁 Project Structure

```
student_placement_dashboard/
├── app.py                     # Streamlit dashboard (entry point)
├── requirements.txt           # Python dependencies
├── README.md                  # This file
├── data/
│   └── placement_data.csv     # Generated dataset (1200 rows)
├── models/
│   ├── model.pkl              # Trained RandomForestClassifier
│   ├── preprocessor.pkl       # Fitted StandardScaler + column schema
│   └── metrics.pkl            # Cached accuracy/CM/report/importances
├── src/
│   ├── generate_data.py       # Synthetic dataset generator
│   ├── preprocessing.py       # Shared train/inference preprocessing
│   └── train_model.py         # Trains + evaluates + saves the model
└── utils/
    └── viz.py                 # Plotly chart builders used by app.py
```

## 📄 File-by-file explanation

| File | Purpose |
|---|---|
| `src/generate_data.py` | Builds a 1200-row synthetic dataset. Encodes plausible relationships (CGPA, internships, projects, communication → higher placement odds; backlogs → lower) plus random noise, so the classification task isn't trivial. Run standalone to regenerate/reseed the data. |
| `src/preprocessing.py` | Single source of truth for feature engineering: fixed-category one-hot encoding for `Branch`, `StandardScaler` for numeric columns. Used by both `train_model.py` and `app.py` so train-time and inference-time transforms can never drift apart. |
| `src/train_model.py` | Loads the CSV, splits train/test (80/20, stratified), trains a `RandomForestClassifier` (`n_estimators=300`, `max_depth=8`, `class_weight="balanced"`), evaluates it, and saves three artifacts to `models/`: the model, the fitted preprocessor, and a metrics bundle (accuracy, AUC, confusion matrix, classification report, feature importances) so the dashboard never has to recompute these at runtime. |
| `models/model.pkl` | The trained Random Forest, saved with `joblib`. |
| `models/preprocessor.pkl` | The fitted `StandardScaler` plus the exact feature column order the model expects — required so a single new student record can be transformed identically to training data. |
| `models/metrics.pkl` | Pre-computed evaluation artifacts (confusion matrix, feature importances, etc.) so the "Model Insights" tab loads instantly instead of retraining. |
| `utils/viz.py` | Plotly figure builders: confusion matrix heatmap, feature importance bar chart, probability gauge, dataset distribution pie, CGPA-vs-outcome box plot. Kept separate from `app.py` to keep layout code and chart code independent. |
| `app.py` | The Streamlit app itself. Three tabs: **Overview** (dataset stats + EDA), **Predict** (input form → probability gauge → downloadable CSV), **Model Insights** (accuracy, AUC, confusion matrix, feature importance, full classification report). |
| `requirements.txt` | Pinned minimum versions for reproducible installs. |

## 🧬 Dataset schema

| Column | Type | Description |
|---|---|---|
| `CGPA` | float (4–10) | Cumulative GPA |
| `Internships` | int (0–5) | Number of internships completed |
| `Projects` | int (0–8) | Number of academic/personal projects |
| `Backlogs` | int (0–6) | Number of pending backlogs |
| `Communication_Skill` | float (1–10) | Self/interview-rated communication score |
| `Aptitude_Score` | float (0–100) | Aptitude test score |
| `SSC_Percentage` | float (40–100) | 10th grade percentage |
| `HSC_Percentage` | float (40–100) | 12th grade percentage |
| `Extra_Curricular` | int (0/1) | Active in extracurriculars |
| `Branch` | categorical | One of CSE, IT, ECE, Mechanical, Civil, EEE |
| `Placed` | int (0/1) | Target — placement outcome |

To use real data, format your CSV with these exact column names and drop it at
`data/placement_data.csv`, then re-run `python src/train_model.py`.

## 🚀 Setup & Run

```bash
# 1. Create environment (recommended)
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Generate the dataset (skip if you already have data/placement_data.csv)
python src/generate_data.py

# 4. Train the model
python src/train_model.py

# 5. Launch the dashboard
streamlit run app.py
```

The app opens at `http://localhost:8501`.

## 📊 Current model performance (synthetic data)

- **Accuracy:** ~65.8%
- **ROC-AUC:** ~0.63
- **Top features:** CGPA, Communication Skill, Aptitude Score, HSC %, SSC %

These numbers are intentionally modest — see the honesty note above.

## 🔧 Retraining / extending

- Change generator parameters in `src/generate_data.py` (e.g. sample size,
  noise level) and rerun it, then rerun `train_model.py`.
- Swap the Random Forest for another `sklearn` classifier in `train_model.py`
  — the rest of the pipeline (preprocessing, dashboard, metrics) doesn't need
  to change as long as the new model exposes `.predict()` / `.predict_proba()`.
- Add columns: update `NUMERIC_FEATURES`/`CATEGORICAL_FEATURES` in
  `src/preprocessing.py`, the generator, and the form in `app.py`'s Predict tab.
