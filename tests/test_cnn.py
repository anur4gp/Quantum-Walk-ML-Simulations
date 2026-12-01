"""CNN classifier tests (CLAUDE.md Sec. 7.3): layer-width schedules, then the Classifier contract."""

from __future__ import annotations

import numpy as np
import pytest

from models.base import Classifier
from models.cnn import CNNClassifier, bottom_up_filters, top_down_filters

N_SITES = 61


def test_top_down_halves_from_the_lattice_size() -> None:
    """Paper A: 2N+1, then half, quarter, eighth, rounded up."""
    assert top_down_filters(201) == (201, 101, 51, 26)


def test_bottom_up_geometric_is_the_geomspace_ladder_from_the_output() -> None:
    """Rung 0 is the 2-node output; with top 32 the ladder is 2, 4, 8, 16, 32."""
    assert bottom_up_filters(4, 32) == (32, 16, 8, 4)
    assert bottom_up_filters(4, 64, schedule="linear") == (64, 49, 33, 18)


def test_bottom_up_power_steepness_keeps_layers_narrow_near_the_output() -> None:
    steep = bottom_up_filters(4, 64, schedule="power", steepness=3.0)
    shallow = bottom_up_filters(4, 64, schedule="power", steepness=0.5)
    assert steep[0] == shallow[0] == 64
    assert all(a <= b for a, b in zip(steep, shallow))


def test_bottom_up_accepts_a_custom_schedule() -> None:
    assert bottom_up_filters(2, 10, schedule=lambda s: s) == (10, 6)


def _synthetic(n_per_class: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Two edge peaks (label 0) vs one central peak (label 1), with noise."""
    x = np.arange(N_SITES, dtype=np.float64)
    two = np.exp(-((x - 8) ** 2) / 8) + np.exp(-((x - 52) ** 2) / 8)
    one = np.exp(-((x - 30) ** 2) / 20)
    X = np.vstack([two + 0.05 * rng.random((n_per_class, N_SITES)),
                   one + 0.05 * rng.random((n_per_class, N_SITES))])
    return X / X.sum(axis=1, keepdims=True), np.repeat([0, 1], n_per_class)


@pytest.fixture(scope="module")
def fitted() -> tuple[CNNClassifier, np.ndarray, np.ndarray]:
    X, y = _synthetic(60, np.random.default_rng(0))
    clf = CNNClassifier(filters=bottom_up_filters(2, 8), epochs=15, random_state=0)
    return clf.fit(X, y), X, y


def test_cnn_satisfies_the_classifier_contract(fitted) -> None:
    clf, X, y = fitted
    assert isinstance(clf, Classifier)
    proba = clf.predict_proba(X)
    assert proba.shape == (X.shape[0], 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-5)
    assert clf.score(X, y) == 1.0
    # Column 0 is P(delocalized): high on the two-peak class.
    assert (proba[y == 0, 0] > 0.5).all() and (proba[y == 1, 0] < 0.5).all()


def test_cnn_defaults_to_paper_a_top_down_widths(fitted) -> None:
    X, y = fitted[1], fitted[2]
    clf = CNNClassifier(epochs=1).fit(X, y)
    assert clf.filters_ == top_down_filters(N_SITES)


def test_cnn_is_deterministic_for_a_seed(fitted) -> None:
    _, X, y = fitted
    a = CNNClassifier(filters=(8, 4), epochs=2, random_state=3).fit(X, y).predict_proba(X)
    b = CNNClassifier(filters=(8, 4), epochs=2, random_state=3).fit(X, y).predict_proba(X)
    np.testing.assert_array_equal(a, b)


def test_cnn_rejects_one_class(fitted) -> None:
    _, X, _ = fitted
    with pytest.raises(ValueError):
        CNNClassifier().fit(X, np.zeros(X.shape[0], dtype=int))
