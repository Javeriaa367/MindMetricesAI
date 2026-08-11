"""Unit tests for the module-level data-prep and model-training pipeline."""
import numpy as np
import pytest

from app import (
    all_features_col,
    binary_cols,
    df,
    linear_models,
    linear_targets,
    log_model,
    reduced_features_col,
    rf_classifier_models,
    scaler_all,
    scaler_red,
)


def test_dataframe_has_no_missing_values():
    assert not df.isnull().values.any()


@pytest.mark.parametrize('col', binary_cols)
def test_binary_columns_are_zero_or_one(col):
    assert set(df[col].unique()) <= {0, 1}


def test_first_check_morning_is_mapped_to_ordinal_codes():
    assert set(df['First_Check_Morning'].unique()) <= {0, 1, 2}


def test_feature_columns_exist_and_are_numeric():
    """Dummy columns are bool, which sklearn treats as numeric."""
    for col in all_features_col + reduced_features_col:
        assert col in df.columns
        dtype = df[col].to_numpy().dtype
        assert np.issubdtype(dtype, np.number) or np.issubdtype(dtype, np.bool_), col


def test_reduced_features_are_subset_of_all_features():
    assert set(reduced_features_col) <= set(all_features_col)


def test_scalers_expect_their_feature_counts():
    assert scaler_all.n_features_in_ == len(all_features_col)
    assert scaler_red.n_features_in_ == len(reduced_features_col)


def test_scaled_training_data_is_standardized():
    scaled = scaler_all.transform(df[all_features_col])
    assert np.allclose(scaled.mean(axis=0), 0, atol=1e-8)


def test_a_linear_model_is_trained_per_target():
    assert sorted(linear_models) == sorted(linear_targets)
    for target, model in linear_models.items():
        assert model.coef_.shape == (len(all_features_col),), target


def test_linear_models_predict_a_finite_score():
    row = scaler_all.transform(df[all_features_col].head(1))
    for target, model in linear_models.items():
        prediction = model.predict(row)
        assert prediction.shape == (1,)
        assert np.isfinite(prediction[0]), target


def test_logistic_model_predicts_a_known_addiction_level():
    row = scaler_all.transform(df[all_features_col].head(1))
    assert log_model.predict(row)[0] in set(log_model.classes_)
    assert set(log_model.classes_) == set(df['Addiction_Level'].unique())


def test_a_random_forest_is_trained_per_target_on_reduced_features():
    assert sorted(rf_classifier_models) == sorted(linear_targets)
    for target, model in rf_classifier_models.items():
        assert model.n_features_in_ == len(reduced_features_col), target
        assert set(model.classes_) <= {0, 1}, target


def test_random_forests_predict_a_binary_label():
    row = scaler_red.transform(df[reduced_features_col].head(1))
    for target, model in rf_classifier_models.items():
        assert model.predict(row)[0] in (0, 1), target
