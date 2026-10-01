"""Unit tests for the input-validation helpers in app.py."""
import pytest

from app import FIELD_BOUNDS, VALID_CHOICES, get_clamped_float, get_valid_choice


@pytest.mark.parametrize('field', sorted(FIELD_BOUNDS))
def test_clamped_float_clamps_to_bounds(field):
    lo, hi = FIELD_BOUNDS[field]
    assert get_clamped_float({field: str(lo - 1000)}, field) == lo
    assert get_clamped_float({field: str(hi + 1000)}, field) == hi
    assert get_clamped_float({field: str(lo)}, field) == lo
    assert get_clamped_float({field: str(hi)}, field) == hi


def test_clamped_float_passes_through_in_range_value():
    assert get_clamped_float({'Daily_Usage_Hours': '4.5'}, 'Daily_Usage_Hours') == 4.5


def test_clamped_float_returns_float_for_integer_input():
    value = get_clamped_float({'Posts_Per_Week': '3'}, 'Posts_Per_Week')
    assert isinstance(value, float)
    assert value == 3.0


@pytest.mark.parametrize('bad_value', ['', 'abc', 'NaN?'])
def test_clamped_float_rejects_non_numeric(bad_value):
    with pytest.raises(ValueError):
        get_clamped_float({'FOMO_Score': bad_value}, 'FOMO_Score')


def test_clamped_float_missing_field_raises_keyerror():
    with pytest.raises(KeyError):
        get_clamped_float({}, 'FOMO_Score')


@pytest.mark.parametrize('field', sorted(VALID_CHOICES))
def test_valid_choice_accepts_every_allowed_option(field):
    for allowed in sorted(VALID_CHOICES[field]):
        assert get_valid_choice({field: str(allowed)}, field) == allowed


@pytest.mark.parametrize('field', sorted(VALID_CHOICES))
@pytest.mark.parametrize('bad_value', ['-1', '99'])
def test_valid_choice_falls_back_to_smallest_option(field, bad_value):
    assert get_valid_choice({field: bad_value}, field) == min(VALID_CHOICES[field])


def test_valid_choice_truncates_float_input():
    assert get_valid_choice({'First_Check_Morning': '2.9'}, 'First_Check_Morning') == 2


def test_valid_choice_missing_field_raises_keyerror():
    with pytest.raises(KeyError):
        get_valid_choice({}, 'Late_Night_Usage')
