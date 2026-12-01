"""CNN classifier (Paper A, Sec. III B 3; CLAUDE.md Sec. 7.3).

Conv1D stack, kernel size 3, dropout, a dense 2-neuron softmax output,
SparseCategoricalCrossentropy, 10 epochs; L2 lambda = 0.01 for random
translation only (pass ``l2=0.01``).

Two ways to size the conv layers:

- ``top_down_filters`` -- Paper A / the grad student: anchor at the input,
  2N+1 filters, then halve each layer (round up).
- ``bottom_up_filters`` -- anchor at the 2-node output and climb a ladder up to
  ``top`` filters, the way the RUSIS parallel-tempering code built its
  temperature ladder (``np.geomspace(t_min, t_max, M)``). Not a Paper A method.

Not pinned by Paper A as restated in CLAUDE.md, so *our* choices: ReLU
activation, no pooling, Adam at lr 1e-3, batch 32, and the dropout placement
(0.5 after every conv layer, 0.2 in front of the dense output).
"""

from __future__ import annotations

import math
from typing import Callable, Sequence, Union

import numpy as np

from data.preprocess import normalize_pmax

N_CLASSES: int = 2
KERNEL_SIZE_PAPER_A: int = 3
EPOCHS_PAPER_A: int = 10
L2_RANDOM_TRANSLATION: float = 0.01

#: Fraction of the way up the ladder, as a function of rung position s in [0, 1].
Schedule = Union[str, Callable[[np.ndarray], np.ndarray]]


def top_down_filters(n_sites: int, n_layers: int = 4) -> tuple[int, ...]:
    """Paper A: ``n_sites``, then half, quarter, eighth, ... (round up)."""
    return tuple(math.ceil(n_sites / 2**k) for k in range(n_layers))


def bottom_up_filters(
    n_layers: int = 4,
    top: int = 64,
    *,
    schedule: Schedule = "geometric",
    steepness: float = 2.0,
    bottom: int = N_CLASSES,
) -> tuple[int, ...]:
    """Conv widths built upward from the ``bottom``-node output to ``top``, returned widest first.

    The ladder has ``n_layers + 1`` rungs; rung 0 is the output layer itself and
    is dropped. ``schedule``:

    - ``"geometric"``: ``np.geomspace(bottom, top)`` -- the RUSIS temperature ladder
    - ``"linear"``: ``np.linspace(bottom, top)``
    - ``"power"``: ``bottom + (top - bottom) * s**steepness``; steepness > 1 stays
      narrow near the output longer, < 1 widens fast
    - any callable mapping rung position ``s`` in [0, 1] to a fraction in [0, 1]
    """
    if n_layers < 1 or top < bottom:
        raise ValueError(f"need n_layers >= 1 and top >= bottom, got {n_layers}, {top}")
    s = np.linspace(0.0, 1.0, n_layers + 1)
    if schedule == "geometric":
        rungs = np.geomspace(bottom, top, n_layers + 1)
    elif schedule == "linear":
        rungs = np.linspace(bottom, top, n_layers + 1)
    elif schedule == "power":
        rungs = bottom + (top - bottom) * s**steepness
    elif callable(schedule):
        rungs = bottom + (top - bottom) * np.asarray(schedule(s), dtype=np.float64)
    else:
        raise ValueError(f"unknown schedule {schedule!r}")
    return tuple(int(math.ceil(w - 1e-9)) for w in rungs[1:][::-1])


class CNNClassifier:
    """Two-class 1D CNN over probability distributions (CLAUDE.md Sec. 7.3).

    ``filters`` is the conv widths, input side first; ``None`` means Paper A's
    ``top_down_filters`` sized at fit time from the lattice. Retrain per lattice.
    """

    def __init__(
        self,
        *,
        filters: Sequence[int] | None = None,
        kernel_size: int = KERNEL_SIZE_PAPER_A,
        dropout: float = 0.5,
        final_dropout: float = 0.2,
        l2: float = 0.0,
        activation: str = "relu",
        epochs: int = EPOCHS_PAPER_A,
        batch_size: int = 32,
        learning_rate: float = 1e-3,
        normalize: bool = True,
        random_state: int = 0,
        verbose: int = 0,
    ) -> None:
        self.filters = None if filters is None else tuple(int(f) for f in filters)
        self.kernel_size = kernel_size
        self.dropout = dropout
        self.final_dropout = final_dropout
        self.l2 = l2
        self.activation = activation
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.normalize = normalize
        self.random_state = random_state
        self.verbose = verbose

    def _prepare(self, X: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(X, dtype=np.float64))
        arr = normalize_pmax(arr) if self.normalize else arr
        return arr[..., np.newaxis].astype(np.float32)  # (n, sites, 1 channel)

    def _build(self, n_sites: int):
        import keras

        reg = keras.regularizers.L2(self.l2) if self.l2 else None
        layers = [keras.Input(shape=(n_sites, 1))]
        for f in self.filters_:
            layers += [keras.layers.Conv1D(f, self.kernel_size, activation=self.activation,
                                           kernel_regularizer=reg),
                       keras.layers.Dropout(self.dropout)]
        layers += [keras.layers.Flatten(),
                   keras.layers.Dropout(self.final_dropout),
                   keras.layers.Dense(N_CLASSES, activation="softmax", kernel_regularizer=reg)]
        model = keras.Sequential(layers)
        model.compile(optimizer=keras.optimizers.Adam(self.learning_rate),
                      loss=keras.losses.SparseCategoricalCrossentropy(),
                      metrics=["accuracy"])
        return model

    def fit(self, X: np.ndarray, y: np.ndarray) -> "CNNClassifier":
        """Train on labelled distributions; ``y`` must contain both classes."""
        import keras

        y = np.asarray(y)
        classes = np.unique(y)
        if not np.array_equal(classes, np.array([0, 1])):
            raise ValueError(
                f"expected both classes 0 (delocalized) and 1 (localized), got {classes}"
            )
        Xp = self._prepare(X)
        self.filters_ = self.filters or top_down_filters(Xp.shape[1])
        keras.utils.set_random_seed(self.random_state)
        self._model = self._build(Xp.shape[1])
        self.history_ = self._model.fit(Xp, y, epochs=self.epochs, batch_size=self.batch_size,
                                        shuffle=True, verbose=self.verbose).history
        self.n_features_in_ = Xp.shape[1]
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """``(n_samples, 2)``, columns ``[P(deloc), P(loc)]`` -- softmax index = label."""
        return np.asarray(self._model.predict(self._prepare(X), verbose=0), dtype=np.float64)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        return float(np.mean(self.predict(X) == np.asarray(y)))

    @property
    def n_iter(self) -> int:
        """Epochs run."""
        return len(self.history_["loss"])

    @property
    def n_params(self) -> int:
        return int(self._model.count_params())
