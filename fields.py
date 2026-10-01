"""Single source of truth for the assessment's fields and result rows.

Both the prediction pipeline (app.py) and the template (templates/index.html
via templates/_macros.html) read their field definitions from here, so a
field's bounds, label, default and rendering only ever have to be declared
once.
"""

import logging

import numpy as np

logger = logging.getLogger(__name__)


class InvalidInputError(ValueError):
    """Raised when a submitted form field is missing or not usable.

    The message is safe to show to the user; it never contains internals.
    """


# ==========================================
# INPUT VALIDATION
# ==========================================
# Server-side bounds so a direct POST (bypassing the UI's sliders/toggles)
# can't send an out-of-domain value that silently produces a garbage
# extrapolated prediction. Values are clamped rather than rejected, so the
# app still returns a best-effort result instead of erroring on edge cases.
FIELD_BOUNDS = {
    # Bounds below reflect the observed min/max in the training CSV, with a
    # small margin so the clamp doesn't reject legitimate edge-case users.
    'Daily_Usage_Hours': (0.0, 15.0),       # observed 0.5-12
    'Notifications_Per_Day': (0.0, 200.0),  # observed 5-165
    'Platforms_Used_Count': (1.0, 10.0),    # observed 1-8
    'Posts_Per_Week': (0.0, 20.0),          # observed 0-12
    'Scroll_Without_Purpose': (0.0, 10.0),  # observed 0-10
    'Social_Comparison_Score': (0.0, 10.0), # observed 0-10
    'FOMO_Score': (0.0, 10.0),              # observed 0-10
    'Sleep_Quality_Score': (0.0, 10.0),     # observed 0-10
}

VALID_CHOICES = {
    'Late_Night_Usage': {0, 1},
    'Failed_To_Cut_Back': {0, 1},
    'First_Check_Morning': {0, 1, 2},
}


def get_required_float(form, field_name):
    """Parse a form field as float, raising InvalidInputError if unusable."""
    if field_name not in form:
        raise InvalidInputError(f'Missing required field: {field_name}.')
    raw = form[field_name].strip()
    try:
        value = float(raw)
    except ValueError as exc:
        raise InvalidInputError(f'{field_name} must be a number (got {raw!r}).') from exc
    if not np.isfinite(value):
        raise InvalidInputError(f'{field_name} must be a finite number (got {raw!r}).')
    return value


def get_clamped_float(form, field_name):
    """Parse a form field as float and clamp it to FIELD_BOUNDS[field_name]."""
    value = get_required_float(form, field_name)
    lo, hi = FIELD_BOUNDS[field_name]
    clamped = max(lo, min(hi, value))
    if clamped != value:
        logger.info('Clamped %s from %s to %s (allowed range %s-%s).',
                    field_name, value, clamped, lo, hi)
    return clamped


def get_valid_choice(form, field_name):
    """Parse a form field as int and ensure it's one of VALID_CHOICES[field_name].

    Falls back to the smallest valid option if an unexpected value is sent
    (e.g. a hand-crafted POST request outside the UI's fixed option set).
    """
    value = int(get_required_float(form, field_name))
    allowed = VALID_CHOICES[field_name]
    if value not in allowed:
        fallback = min(allowed)
        logger.info('Unexpected value %s for %s; falling back to %s (allowed: %s).',
                    value, field_name, fallback, sorted(allowed))
        return fallback
    return value


def parse_form(form):
    """Validate every declared field and return {field_name: numeric value}."""
    values = {name: get_clamped_float(form, name) for name in FIELD_BOUNDS}
    values.update(
        {name: float(get_valid_choice(form, name)) for name in VALID_CHOICES}
    )
    return values


# ==========================================
# FEATURES & TARGETS
# ==========================================
# Non-dummy features, in the order the models are trained on. The encoded
# Primary_Platform dummy columns are appended at runtime in app.py.
BASE_FEATURES = [
    'Platforms_Used_Count', 'Posts_Per_Week', 'Late_Night_Usage',
    'First_Check_Morning', 'Notifications_Per_Day', 'Daily_Usage_Hours',
    'Scroll_Without_Purpose', 'Social_Comparison_Score', 'Failed_To_Cut_Back',
    'FOMO_Score', 'Sleep_Quality_Score'
]

REDUCED_FEATURES = [
    'Daily_Usage_Hours', 'Notifications_Per_Day',
    'FOMO_Score', 'Sleep_Quality_Score', 'Scroll_Without_Purpose'
]

LINEAR_TARGETS = [
    'Productivity_Loss_Score',
    'Mental_Wellbeing_Score',
    'Depression_Score',
    'Loneliness_Score',
    'Self_Esteem_Score'
]

LOGISTIC_TARGET = 'Addiction_Level'

BINARY_COLS = ['Late_Night_Usage', 'Tried_To_Cut_Back', 'Failed_To_Cut_Back']

FIRST_CHECK_MAPPING = {'Within 5 min': 0, '5-30 min': 1, 'After 30 min': 2}


def rf_key(target):
    """Result key holding the Random Forest flag for a linear target."""
    return target.replace('_Score', '_RF')


# ==========================================
# FORM RENDERING
# ==========================================
NUMBER_FIELDS = [
    {'name': 'Daily_Usage_Hours', 'label': 'Daily Usage Hours',
     'icon': 'fa-regular fa-clock', 'value': '4.5', 'step': '0.1',
     'suffix': 'hrs/day'},
    {'name': 'Notifications_Per_Day', 'label': 'Notifications Per Day',
     'icon': 'fa-solid fa-bell', 'value': '50'},
    {'name': 'Platforms_Used_Count', 'label': 'Platforms Used Count',
     'icon': 'fa-solid fa-layer-group', 'value': '3'},
    {'name': 'Posts_Per_Week', 'label': 'Posts Per Week',
     'icon': 'fa-solid fa-share-nodes', 'value': '2'},
]

# The exact platform strings the training data contains (get_dummies with
# drop_first=True drops 'Facebook' alphabetically, so a selection of
# 'Facebook' correctly produces an all-zero dummy vector — that's expected
# one-hot behavior, not a bug). Anything outside this set (e.g. a
# hand-crafted POST) also safely falls back to the all-zero/reference vector.
PLATFORM_OPTIONS = [
    'Instagram', 'TikTok', 'YouTube', 'Facebook', 'Snapchat', 'Twitter/X'
]

SLIDER_FIELDS = [
    {'name': 'FOMO_Score', 'label': 'FOMO Score', 'icon': 'fa-solid fa-bolt',
     'value': 5,
     'hint': '0 = Rarely fear missing out · 10 = Constantly anxious about missing out'},
    {'name': 'Sleep_Quality_Score', 'label': 'Sleep Quality Score',
     'icon': 'fa-solid fa-moon', 'value': 6,
     'hint': '0 = Very poor sleep · 10 = Excellent, restorative sleep'},
    {'name': 'Scroll_Without_Purpose', 'label': 'Scroll W/o Purpose',
     'icon': 'fa-solid fa-compass', 'value': 5,
     'hint': '0 = Rarely scroll aimlessly · 10 = Scroll aimlessly for long stretches'},
    {'name': 'Social_Comparison_Score', 'label': 'Social Comparison',
     'icon': 'fa-solid fa-users', 'value': 5,
     'hint': '0 = Rarely compare yourself to others · 10 = Constantly compare yourself to others'},
]

CHOICE_FIELDS = [
    {'name': 'Late_Night_Usage', 'label': 'Late Night Usage',
     'icon': 'fa-solid fa-cloud-moon', 'columns': 2,
     'options': [(1, 'Yes'), (0, 'No')]},
    {'name': 'First_Check_Morning', 'label': 'First Check in the Morning',
     'icon': 'fa-solid fa-sun', 'columns': 3, 'compact': True,
     'options': [(0, '< 5 min'), (1, '5–30 min'), (2, '> 30 min')]},
    {'name': 'Failed_To_Cut_Back', 'label': 'Failed to Cut Back',
     'icon': 'fa-solid fa-rotate-left', 'columns': 2,
     'options': [(1, 'Yes'), (0, 'No')]},
]


# ==========================================
# RESULT RENDERING
# ==========================================
LOW_CONFIDENCE_HINT = (
    'This model showed almost no measurable relationship with the inputs '
    'during testing (R² ≈ 0). Treat this number as exploratory, not '
    'diagnostic.'
)

# Continuous (linear model) rows. `validated` rows get the teal bar and the
# "Validated" badge; the rest get the low-confidence caveat.
SCORE_ROWS = [
    {'key': 'Mental_Wellbeing_Score', 'label': 'Mental Wellbeing', 'validated': True},
    {'key': 'Productivity_Loss_Score', 'label': 'Productivity Loss'},
    {'key': 'Depression_Score', 'label': 'Depression Score'},
    {'key': 'Loneliness_Score', 'label': 'Loneliness Score'},
    {'key': 'Self_Esteem_Score', 'label': 'Self Esteem Score'},
]

# Random Forest rows. Each flag is 1 when the predicted score is above the
# training sample's median; `high_is_good` says whether that's a good thing.
RISK_ROWS = [
    {'key': 'Mental_Wellbeing_RF', 'label': 'Mental Wellbeing', 'high_is_good': True,
     'high_label': 'Above Average', 'low_label': 'Below Average'},
    {'key': 'Productivity_Loss_RF', 'label': 'Productivity Loss', 'high_is_good': False,
     'high_label': 'High Loss', 'low_label': 'Low Loss'},
    {'key': 'Depression_RF', 'label': 'Depression', 'high_is_good': False,
     'high_label': 'Elevated', 'low_label': 'Typical'},
    {'key': 'Loneliness_RF', 'label': 'Loneliness', 'high_is_good': False,
     'high_label': 'Elevated', 'low_label': 'Typical'},
    {'key': 'Self_Esteem_RF', 'label': 'Self Esteem', 'high_is_good': True,
     'high_label': 'Above Average', 'low_label': 'Below Average'},
]

ADDICTION_ICON_CLASSES = {
    'Severe': 'text-coral-600',
    'High': 'text-coral-500',
    'Moderate': 'text-amber-500',
}
ADDICTION_ICON_CLASS_DEFAULT = 'text-teal-600'

ADDICTION_BADGE_CLASSES = {
    'Severe': 'bg-coral-600 text-white',
    'High': 'bg-coral-100 text-coral-600',
    'Moderate': 'bg-amber-100 text-amber-600',
}
ADDICTION_BADGE_CLASS_DEFAULT = 'bg-teal-100 text-teal-700'


TEMPLATE_CONTEXT = {
    'field_bounds': FIELD_BOUNDS,
    'number_fields': NUMBER_FIELDS,
    'platform_options': PLATFORM_OPTIONS,
    'slider_fields': SLIDER_FIELDS,
    'choice_fields': CHOICE_FIELDS,
    'score_rows': SCORE_ROWS,
    'risk_rows': RISK_ROWS,
    'low_confidence_hint': LOW_CONFIDENCE_HINT,
    'addiction_icon_classes': ADDICTION_ICON_CLASSES,
    'addiction_icon_class_default': ADDICTION_ICON_CLASS_DEFAULT,
    'addiction_badge_classes': ADDICTION_BADGE_CLASSES,
    'addiction_badge_class_default': ADDICTION_BADGE_CLASS_DEFAULT,
}
