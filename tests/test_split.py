"""Veri bölmesinin değişmezleri (veri seti yoksa atlanır).

Çalıştırma:
    python -m pytest tests
"""

import os

import pytest

from config.config import CATEGORIES, OFFICIAL_SPLIT_CSV
from common.dataset import get_category_split

pytestmark = pytest.mark.skipif(not OFFICIAL_SPLIT_CSV.exists(), reason="VisA veri seti bulunamadı")


@pytest.mark.parametrize("split_mode", ["official", "custom"])
@pytest.mark.parametrize("category", CATEGORIES)
def test_split_is_disjoint_and_complete(category, split_mode):
    train, val, test = get_category_split(category, split_mode=split_mode)
    test_paths = {p for p, _, _ in test}

    assert train and val and test
    assert not set(train) & set(val), "train ve validation kesişiyor"
    assert not set(train) & test_paths, "train görüntüsü testte"
    assert not set(val) & test_paths, "validation görüntüsü testte"
    assert all("Normal" in p for p in train + val), "train/validation'da anomali var"

    for path, label, mask in test:
        assert os.path.exists(path)
        if label == 1:
            assert mask is not None and os.path.exists(mask), f"maske yok: {path}"
        else:
            assert mask is None


def test_split_is_deterministic():
    assert get_category_split(CATEGORIES[0]) == get_category_split(CATEGORIES[0])
