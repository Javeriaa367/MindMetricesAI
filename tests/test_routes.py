"""Unit tests for the Flask routes."""
import pytest

from app import KNOWN_PLATFORMS, encoded_platform_cols

RESULT_KEYS = [
    'Addiction_Level',
    'Productivity_Loss_Score', 'Mental_Wellbeing_Score', 'Depression_Score',
    'Loneliness_Score', 'Self_Esteem_Score',
    'Productivity_Loss_RF', 'Mental_Wellbeing_RF', 'Depression_RF',
    'Loneliness_RF', 'Self_Esteem_RF',
]


def test_home_renders_form(client):
    response = client.get('/')
    assert response.status_code == 200
    body = response.get_data(as_text=True)
    assert 'Daily_Usage_Hours' in body
    assert 'Error occurred' not in body


def test_home_rejects_post(client):
    assert client.post('/').status_code == 405


def test_predict_rejects_get(client):
    assert client.get('/predict').status_code == 405


def test_predict_returns_all_results(client, form, monkeypatch):
    captured = {}
    import app as app_module

    real_render = app_module.render_template

    def spy(template_name, **context):
        captured.update(context)
        return real_render(template_name, **context)

    monkeypatch.setattr(app_module, 'render_template', spy)

    response = client.post('/predict', data=form)
    assert response.status_code == 200
    assert 'error_text' not in captured, captured.get('error_text')

    results = captured['prediction_text']
    assert sorted(results) == sorted(RESULT_KEYS)
    assert isinstance(results['Addiction_Level'], str)
    for key in RESULT_KEYS:
        if key.endswith('_RF'):
            assert results[key] in (0, 1)
        elif key != 'Addiction_Level':
            assert isinstance(results[key], float)
            assert round(results[key], 2) == results[key]


@pytest.mark.parametrize('platform', sorted(KNOWN_PLATFORMS))
def test_predict_accepts_every_known_platform(client, form, platform):
    form['Primary_Platform'] = platform
    response = client.post('/predict', data=form)
    assert response.status_code == 200
    assert 'Error occurred' not in response.get_data(as_text=True)


@pytest.mark.parametrize('platform', ['', 'MySpace', 'instagram'])
def test_predict_tolerates_unknown_platform(client, form, platform):
    """Unknown platforms fall back to the all-zero reference dummy vector."""
    form['Primary_Platform'] = platform
    response = client.post('/predict', data=form)
    assert response.status_code == 200
    assert 'Error occurred' not in response.get_data(as_text=True)


def test_predict_missing_platform_field_is_optional(client, form):
    del form['Primary_Platform']
    response = client.post('/predict', data=form)
    assert response.status_code == 200
    assert 'Error occurred' not in response.get_data(as_text=True)


@pytest.mark.parametrize('missing', [
    'Platforms_Used_Count', 'Posts_Per_Week', 'Late_Night_Usage',
    'First_Check_Morning', 'Notifications_Per_Day', 'Daily_Usage_Hours',
    'Scroll_Without_Purpose', 'Social_Comparison_Score', 'Failed_To_Cut_Back',
    'FOMO_Score', 'Sleep_Quality_Score',
])
def test_predict_renders_error_for_missing_field(client, form, missing):
    del form[missing]
    response = client.post('/predict', data=form)
    assert response.status_code == 200
    assert 'Error occurred' in response.get_data(as_text=True)


def test_predict_renders_error_for_non_numeric_field(client, form):
    form['Daily_Usage_Hours'] = 'not-a-number'
    response = client.post('/predict', data=form)
    assert response.status_code == 200
    assert 'Error occurred' in response.get_data(as_text=True)


def test_predict_clamps_out_of_range_values_instead_of_erroring(client, form):
    form['Daily_Usage_Hours'] = '9999'
    form['Notifications_Per_Day'] = '-9999'
    response = client.post('/predict', data=form)
    assert response.status_code == 200
    assert 'Error occurred' not in response.get_data(as_text=True)


def test_predict_is_deterministic(client, form):
    first = client.post('/predict', data=form).get_data(as_text=True)
    second = client.post('/predict', data=form).get_data(as_text=True)
    assert first == second


def test_platform_dummy_columns_match_known_platforms():
    """drop_first=True drops one reference category from the known set."""
    dummy_platforms = {col.removeprefix('Primary_Platform_') for col in encoded_platform_cols}
    assert dummy_platforms < KNOWN_PLATFORMS
    assert len(dummy_platforms) == len(KNOWN_PLATFORMS) - 1
