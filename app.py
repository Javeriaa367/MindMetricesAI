import logging
import os
from flask import Flask, render_template, request
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestClassifier

import fields
from fields import (
    BASE_FEATURES, BINARY_COLS, FIRST_CHECK_MAPPING, LINEAR_TARGETS,
    LOGISTIC_TARGET, REDUCED_FEATURES, parse_form, rf_key,
)

app = Flask(__name__)

# The only endpoint accepts a small fixed set of numeric form fields, so cap the
# request body well below that to reject oversized uploads outright.
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024

logger = logging.getLogger(__name__)


@app.after_request
def set_security_headers(response):
    response.headers.setdefault('X-Content-Type-Options', 'nosniff')
    response.headers.setdefault('X-Frame-Options', 'DENY')
    response.headers.setdefault('Referrer-Policy', 'no-referrer')
    return response


@app.context_processor
def inject_field_config():
    """Make the shared field/row definitions available to every template."""
    return fields.TEMPLATE_CONTEXT


# ==========================================
# DATA LOADING & MODEL TRAINING PIPELINE
# ==========================================
def fill_missing_values(frame):
    """Impute numeric columns with the median and object columns with the mode."""
    for col in frame.select_dtypes(include=['float64', 'int64']).columns:
        frame[col] = frame[col].fillna(frame[col].median())
    for col in frame.select_dtypes(include=['object']).columns:
        frame[col] = frame[col].fillna(frame[col].mode()[0])
    return frame


df = fill_missing_values(pd.read_csv('social_media_addiction_mental_wellbeing.csv'))

# Mapping categorical features
for col in BINARY_COLS:
    if col in df.columns:
        df[col] = df[col].map({'Yes': 1, 'No': 0})

if 'First_Check_Morning' in df.columns:
    df['First_Check_Morning'] = df['First_Check_Morning'].astype(str).str.strip()
    df['First_Check_Morning'] = df['First_Check_Morning'].map(FIRST_CHECK_MAPPING).fillna(0)

df = pd.get_dummies(df, columns=['Primary_Platform'], drop_first=True)
encoded_platform_cols = [col for col in df.columns if col.startswith('Primary_Platform_')]

all_features_col = BASE_FEATURES + encoded_platform_cols

# Scalers for All Features vs Reduced Features
scaler_all = StandardScaler()
X_all_scaled = scaler_all.fit_transform(df[all_features_col])

scaler_red = StandardScaler()
X_red_scaled = scaler_red.fit_transform(df[REDUCED_FEATURES])

# ==========================================
# MODEL TRAINING ACCORDING TO YOUR RULES
# ==========================================

# A. Standard Linear Regression for all 5 targets (Using ALL Features, No Regularization/Poly)
linear_models = {}
for target in LINEAR_TARGETS:
    lin_reg = LinearRegression()
    lin_reg.fit(X_all_scaled, df[target])
    linear_models[target] = lin_reg

# B. Standard Logistic Regression for Addiction Level (Using ALL Features)
log_model = LogisticRegression(max_iter=1000)
log_model.fit(X_all_scaled, df[LOGISTIC_TARGET])

# C. Random Forest Classifier for other targets (Using REDUCED 5 Features & Median Binary Threshold)
rf_classifier_models = {}
for target in LINEAR_TARGETS:
    y_bin = (df[target] > df[target].median()).astype(int)

    rf_clf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_clf.fit(X_red_scaled, y_bin)
    rf_classifier_models[target] = rf_clf


def encode_platform(selected_platform):
    """One-hot encode a Primary_Platform selection into the trained dummy columns.

    If the selection was the reference category dropped by drop_first=True (or
    is unknown, e.g. a hand-crafted POST), this correctly leaves the whole
    dummy vector at zero.
    """
    platform_col_name = f'Primary_Platform_{selected_platform}'
    return [1 if col == platform_col_name else 0 for col in encoded_platform_cols]


# ==========================================
# FLASK ROUTES
# ==========================================
@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Form inputs capture (validated / clamped to sane domain ranges)
        values = parse_form(request.form)
        platform_dummies = encode_platform(
            request.form.get('Primary_Platform', '').strip()
        )

        input_all = [values[col] for col in BASE_FEATURES] + platform_dummies
        input_all_scaled = scaler_all.transform([input_all])

        input_red = [values[col] for col in REDUCED_FEATURES]
        input_red_scaled = scaler_red.transform([input_red])

        # Predictions Execution
        results = {
            LOGISTIC_TARGET: str(log_model.predict(input_all_scaled)[0]),
        }
        for target in LINEAR_TARGETS:
            # Linear Regression continuous score (all features) plus the
            # Random Forest above/below-median flag (reduced 5 features).
            results[target] = round(linear_models[target].predict(input_all_scaled)[0], 2)
            results[rf_key(target)] = int(
                rf_classifier_models[target].predict(input_red_scaled)[0]
            )

        return render_template('index.html', prediction_text=results)

    except Exception:
        # Log the details server-side; never echo exception text back to the
        # client, since it can leak file paths, column names and stack context.
        logger.exception('Prediction failed')
        return render_template(
            'index.html',
            error_text='Could not generate a prediction. Please check your inputs and try again.',
        )


if __name__ == '__main__':
    # Debug mode is OFF by default. Set FLASK_DEBUG=1 in your local shell
    # (never in production) to enable the interactive debugger/auto-reload.
    debug_mode = os.environ.get('FLASK_DEBUG', '0') == '1'
    port = int(os.environ.get('PORT', 5000))
    app.run(debug=debug_mode, host='0.0.0.0', port=port)
