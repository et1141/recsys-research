import math

import pytest

from recsysup.recbole_compat import apply_numpy2_compat
from recsysup.training.engine import truncated

apply_numpy2_compat()
from recbole.utils import early_stopping

STOPPING_STEP = 10


def recbole_loop(scores, epochs):
    """Epochs completed and final cur_step of RecBole's fit loop (eval_step 1)."""
    best, cur_step, completed = -math.inf, 0, 0
    for score in scores[:epochs]:
        completed += 1
        best, cur_step, stop, _ = early_stopping(score, best, cur_step, STOPPING_STEP)
        if stop:
            break
    return completed, cur_step


@pytest.mark.parametrize(
    "epochs, expected",
    [
        (11, True),  # budget ends with cur_step == stopping_step: no stop yet
        (12, False),  # cur_step 11 > 10: early stopping fires in the last epoch
        (20, False),  # early stopping fires before the budget ends
    ],
)
def test_truncated_boundary_follows_recbole_early_stopping(epochs, expected):
    scores = [1.0] + [0.0] * 30  # best at epoch 1, never improved
    completed, cur_step = recbole_loop(scores, epochs)
    assert truncated(completed, epochs, cur_step, STOPPING_STEP) is expected


def test_improving_until_the_last_epoch_is_truncated():
    completed, cur_step = recbole_loop([0.1 * k for k in range(5)], 5)
    assert truncated(completed, 5, cur_step, STOPPING_STEP)
