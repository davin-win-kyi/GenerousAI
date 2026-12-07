import os

import pytest

from farmstudy.engine import config_from_toml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture
def farm():
    return config_from_toml(os.path.join(ROOT, "configs", "farm.toml"))
