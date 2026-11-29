import numpy as np
import pandas as pd
import pytest

from opd.monitor import mae_by_group, psi, psi_table, should_promote, split_by_date


def test_psi_is_zero_for_identical_data():
    x = np.arange(100)
    assert psi(x, x) == pytest.approx(0.0, abs=1e-9)


def test_psi_grows_with_a_bigger_shift():
    rng = np.random.default_rng(0)
    ref = rng.normal(40, 10, 1000)
    small = psi(ref, rng.normal(42, 10, 1000))
    big = psi(ref, rng.normal(75, 10, 1000))
    assert 0 <= small < 0.1 < big


def test_psi_counts_values_outside_the_train_range():
    ref = np.arange(0, 81)
    assert psi(ref, np.full(50, 117)) > 1


def test_psi_table_picks_the_moved_column():
    ref = pd.DataFrame({"a": np.arange(100), "b": np.arange(100)})
    cur = pd.DataFrame({"a": np.arange(100), "b": np.arange(100) + 60})
    table = psi_table(ref, cur, ["a", "b"])
    assert max(table, key=table.get) == "b"


def test_split_by_date_sorts_before_cutting():
    df = pd.DataFrame({
        "record_id": [f"R{i}" for i in range(10)],
        "date": [f"2026-07-{d:02d}" for d in (10, 1, 9, 2, 8, 3, 7, 4, 6, 5)],
    })
    fit, check = split_by_date(df, 0.3)
    assert len(fit) == 7 and len(check) == 3
    assert fit["date"].max() < check["date"].min()
    assert list(check["date"]) == ["2026-07-08", "2026-07-09", "2026-07-10"]


@pytest.mark.parametrize("mae_v2,expected", [(85.0, True), (84.0, True), (86.0, False), (100.0, False)])
def test_promotion_needs_at_least_15_percent_lower_mae(mae_v2, expected):
    assert should_promote(100.0, mae_v2, 0.15) is expected


def test_mae_by_group_reports_each_group():
    class Constant:
        def predict(self, X):
            return np.full(len(X), 10.0)

    df = pd.DataFrame({"x": [1, 2, 3, 4], "wing": ["A", "A", "B", "B"], "y": [10, 12, 20, 30]})
    out = mae_by_group(Constant(), df, ["x"], "y", "wing")
    assert out == {"A": 1.0, "B": 15.0}
