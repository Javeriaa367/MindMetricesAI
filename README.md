# MindMetrics AI — Social Media Addiction & Mental Wellbeing Prediction

A Flask web app that trains and serves machine learning models predicting
social-media addiction level and mental wellbeing indicators from
behavioral survey data.

## Problem it solves

Estimates how a person's social media habits relate to markers of
addiction and wellbeing, using a real survey dataset, rather than a fixed
rule-of-thumb.

## Key features

- **Trains on real data** — `social_media_addiction_mental_wellbeing.csv`,
  loaded and cleaned (median/mode imputation) at startup
- **Multiple targets, multiple model types:**
  - Linear Regression for continuous wellbeing/behavior targets
  - Logistic Regression for addiction-level classification
  - Random Forest classifier included alongside
- **Feature engineering** — binary-column mapping, categorical encoding
  (one-hot on platform), a reduced-feature variant alongside the full
  feature set, both separately scaled with `StandardScaler`
- **Web form interface** — users submit inputs via `templates/index.html`
  and receive predictions rendered back in the same page
  (`templates/_macros.html` for shared form/row rendering)

## Tech stack

- **Backend:** Python, Flask
- **ML:** scikit-learn (Linear Regression, Logistic Regression, Random
  Forest, StandardScaler), pandas

## How it works

1. On startup, `app.py` loads and cleans the CSV dataset.
2. Categorical and binary fields are encoded (`fields.py` centralizes the
   column definitions and form-parsing logic).
3. Models are trained in-process against the full feature set and a
   reduced feature set.
4. The web form (`templates/index.html`) collects a new set of inputs,
   which are parsed via `fields.parse_form` and passed to the trained
   models for a live prediction.

## Project structure

```
app.py                                        # Data load, model training, routes
fields.py                                     # Feature/target definitions, form parsing
social_media_addiction_mental_wellbeing.csv   # Training dataset
templates/index.html                          # Form + results UI
templates/_macros.html                        # Shared template macros
requirements.txt
runtime.txt
```

## Installation & setup

```bash
git clone https://github.com/Javeriaa367/MindMetricesAI.git
cd MindMetricesAI
pip install -r requirements.txt
```

## Usage

```bash
python app.py
```
Then open the local URL shown in the terminal and submit the form to get
a prediction.

## Screenshots / demo

*[Not included in this repo — add screenshots here if available.]*

## Live demo

*[No live deployment link found in this repo.]*

## Future improvements

*[Add your own roadmap — e.g. train/test split & reported accuracy
metrics, model persistence instead of retraining on every app start.]*

## Author

**Javeria** — CS student focused on Python, Flask, and applied ML.
GitHub: [@Javeriaa367](https://github.com/Javeriaa367)
