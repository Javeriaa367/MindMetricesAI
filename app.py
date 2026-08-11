import logging
import os
from flask import Flask, render_template, request
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestClassifier

import fields
from fields import (
    BASE_FEATURES, BINARY_COLS, FIRST_CHECK_MAPPING, InvalidInputError,
    LINEAR_TARGETS, LOGISTIC_TARGET, PLATFORM_OPTIONS, REDUCED_FEATURES,
    parse_form, rf_key,
)

logging.basicConfig(
    level=os.environ.get('LOG_LEVEL', 'INFO'),
    format='%(asctime)s %(levelname)s [%(name)s] %(message)s',
)
logger = logging.getLogger(__name__)

app = Flask(__name__)

DATA_FILE = os.environ.get(
    'DATA_FILE',
    os.path.join(os.path.dirname(os.path.abspath(__file__)),
                 'social_media_addiction_mental_wellbeing.csv'),
)


class DataPipelineError(RuntimeError):
    """Raised when the training data is missing or unusable.

    Failing loudly at import time is deliberate: serving requests against a
    half-trained pipeline would return plausible-looking but meaningless
    predictions.
    """


@app.context_processor
def inject_field_config():
    """Make the shared field/row definitions available to every template."""
    return fields.TEMPLATE_CONTEXT


# ==========================================
# DATA LOADING & MODEL TRAINING PIPELINE
# ==========================================
def load_training_data(path):
    """Read the training CSV, raising DataPipelineError if it is unusable."""
    try:
        frame = pd.read_csv(path)
    except FileNotFoundError as exc:
        raise DataPipelineError(
            f'Training data not found at {path!r}. Set DATA_FILE to its location.'
        ) from exc
    except (pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise DataPipelineError(f'Training data at {path!r} could not be parsed: {exc}') from exc
    if frame.empty:
        raise DataPipelineError(f'Training data at {path!r} contains no rows.')
    return frame


def fill_missing_values(frame):
    """Impute numeric columns with the median and object columns with the mode."""
    for col in frame.select_dtypes(include=['float64', 'int64']).columns:
        frame[col] = frame[col].fillna(frame[col].median())
    for col in frame.select_dtypes(include=['object']).columns:
        modes = frame[col].mode()
        if modes.empty:
            # Every value in the column is missing, so there is nothing to
            # impute from; flag it instead of leaving NaNs to surface later as
            # an opaque sklearn error.
            logger.warning('Column %r is entirely empty; leaving values as NaN.', col)
            continue
        frame[col] = frame[col].fillna(modes[0])
    return frame


def map_labels(frame, col, mapping, default, default_label):
    """Map a label column onto its numeric encoding, logging unmapped values.

    Unrecognised labels would otherwise become NaN and quietly poison training.
    """
    mapped = frame[col].map(mapping)
    unmapped = mapped.isna() & frame[col].notna()
    if unmapped.any():
        logger.warning(
            'Column %r has %d value(s) outside %s (e.g. %r); treating them as %s.',
            col, int(unmapped.sum()), sorted(mapping), frame.loc[unmapped, col].iloc[0],
            default_label,
        )
    return mapped.fillna(default)


def require_columns(frame, columns):
    """Fail with one actionable message if the data doesn't match the schema."""
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise DataPipelineError(
            f'Training data at {DATA_FILE!r} is missing required column(s): '
            f"{', '.join(missing)}."
        )
    unusable = sorted(col for col in columns if frame[col].isna().any())
    if unusable:
        raise DataPipelineError(
            'Training data still contains missing values after imputation in '
            f"column(s): {', '.join(unusable)}."
        )


df = fill_missing_values(load_training_data(DATA_FILE))
require_columns(df, ['Primary_Platform'])

# Mapping categorical features
for col in BINARY_COLS:
    if col not in df.columns:
        logger.warning('Expected binary column %r is absent from the training data.', col)
        continue
    df[col] = map_labels(df, col, {'Yes': 1, 'No': 0}, 0, '"No"').astype(int)

if 'First_Check_Morning' in df.columns:
    df['First_Check_Morning'] = df['First_Check_Morning'].astype(str).str.strip()
    df['First_Check_Morning'] = map_labels(
        df, 'First_Check_Morning', FIRST_CHECK_MAPPING, 0, '"Within 5 min"'
    )
else:
    logger.warning('Expected column %r is absent from the training data.', 'First_Check_Morning')

df = pd.get_dummies(df, columns=['Primary_Platform'], drop_first=True)
encoded_platform_cols = [col for col in df.columns if col.startswith('Primary_Platform_')]

all_features_col = BASE_FEATURES + encoded_platform_cols
require_columns(df, all_features_col + REDUCED_FEATURES + LINEAR_TARGETS + [LOGISTIC_TARGET])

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
    if selected_platform not in PLATFORM_OPTIONS:
        logger.info('Unknown Primary_Platform %r; using the reference category.',
                    selected_platform)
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

    except InvalidInputError as exc:
        logger.warning('Rejected prediction request: %s', exc)
        return render_template('index.html', error_text=str(exc)), 400

    except Exception:
        # Unexpected failures must reach the logs with a full traceback; the
        # response stays generic so internals aren't leaked to the client.
        logger.exception('Prediction failed unexpectedly.')
        return render_template(
            'index.html',
            error_text='Something went wrong while generating your prediction. '
                       'Please try again.',
        ), 500


if __name__ == '__main__':
    # Debug mode is OFF by default. Set FLASK_DEBUG=1 in your local shell
    # (never in production) to enable the interactive debugger/auto-reload.
    debug_mode = os.environ.get('FLASK_DEBUG', '0') == '1'
    port = int(os.environ.get('PORT', 5000))
    app.run(debug=debug_mode, host='0.0.0.0', port=port)
