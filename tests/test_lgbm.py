#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""lgbm：训练窗不含 asof 因子；样本不足时回退等权。"""

from __future__ import annotations

import unittest

import numpy as np

from Strategies.lgbm import combine_scores_lgbm, stack_realized_xy
from Strategies._factor_combo import equal_weight_scores


class StackXyTests(unittest.TestCase):
    def test_training_rows_stop_before_asof_factor(self):
        lookback, horizon, n = 5, 3, 12
        need = lookback + horizon
        rng = np.random.default_rng(0)
        close = np.clip(10.0 + rng.normal(0, 0.1, size=(need, n)), 1.0, None)
        mask = np.ones((need, n), dtype=bool)
        only_tail = np.full((need, n), np.nan)
        only_tail[-horizon:] = rng.normal(size=(horizon, n))
        x_tail, _, _ = stack_realized_xy(
            [only_tail], [1.0], close, mask, lookback=lookback, horizon=horizon
        )
        self.assertEqual(x_tail.shape[0], 0)

        only_head = np.full((need, n), np.nan)
        only_head[:lookback] = rng.normal(size=(lookback, n))
        x_head, y_head, _ = stack_realized_xy(
            [only_head], [1.0], close, mask, lookback=lookback, horizon=horizon
        )
        self.assertGreater(x_head.shape[0], 0)
        self.assertEqual(x_head.shape[0], y_head.shape[0])

    def test_fallback_when_history_short(self):
        factor = np.array([[1.0, 2.0, 3.0]], dtype=np.float64)
        close = np.array([[10.0, 10.0, 11.0]], dtype=np.float64)
        mask = np.ones((1, 3), dtype=bool)
        score, model = combine_scores_lgbm(
            [factor],
            [1.0],
            close,
            mask,
            lookback=60,
            horizon=5,
        )
        expect = equal_weight_scores([factor[-1]], [1.0], mask[-1])
        np.testing.assert_allclose(score, expect)
        self.assertIsNone(model)


if __name__ == "__main__":
    unittest.main()
