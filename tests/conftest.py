"""Shared fixtures.

app.py reads its CSV with a relative path at import time, so the repo root
must be both the working directory and on sys.path before importing it.
"""
import os
import sys

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(REPO_ROOT)
sys.path.insert(0, REPO_ROOT)

import app as app_module  # noqa: E402


BASE_FORM = {
    'Platforms_Used_Count': '4',
    'Posts_Per_Week': '3',
    'Late_Night_Usage': '1',
    'First_Check_Morning': '0',
    'Notifications_Per_Day': '50',
    'Daily_Usage_Hours': '4.5',
    'Scroll_Without_Purpose': '5',
    'Social_Comparison_Score': '5',
    'Failed_To_Cut_Back': '0',
    'FOMO_Score': '5',
    'Sleep_Quality_Score': '6',
    'Primary_Platform': 'Instagram',
}


@pytest.fixture(scope='session')
def app():
    return app_module


@pytest.fixture
def client():
    app_module.app.config.update(TESTING=True)
    with app_module.app.test_client() as test_client:
        yield test_client


@pytest.fixture
def form():
    return dict(BASE_FORM)
