"""Negative controls for the checks that admit timings to a workload curve."""
import random
import unittest

import numpy as np

from workload_curve import check_linear, check_neighbors, engine_orders, oracle, ratio_interval


class WorkloadControls(unittest.TestCase):
    def test_a_correct_solve_cannot_certify_a_wrong_query_order(self):
        # Unit penalty: sum(x*y) / (sum(x*x) + 1) = 2.
        x = np.array([[-1.], [1.]])
        query = np.array([[2.], [3.]])
        model = dict(coef=[2.], intercept=1., predictions=[5., 7.])
        args = x, np.array([-2., 4.]), query, "ridge"
        check_linear(model.copy(), *args)
        with self.assertRaises(AssertionError):
            check_linear(dict(model, predictions=[7., 5.]), *args)
        with self.assertRaises(ValueError):
            check_linear(dict(model, predictions=[float("nan"), 7.]), *args)

    def test_coincident_rows_do_not_make_fractional_ids_valid(self):
        x = np.zeros((5, 1))
        q = x[:1]
        args = x, np.zeros(5, dtype=int), q, np.array([0]), oracle(x, q), True
        graph = [[[i, 0.] for i in range(5)]]
        check_neighbors(dict(graph=graph, predictions=[0]), *args)
        graph[0][1][0] = 1.5
        with self.assertRaisesRegex(ValueError, "neighbor IDs"):
            check_neighbors(dict(graph=graph, predictions=[0]), *args)

    def test_reversals_balance_every_engine_pair_and_stay_together(self):
        engines = ["native", "binding", "sklearn"]
        orders = list(engine_orders(engines, 10, random.Random(42), True))
        for a in engines:
            for b in engines:
                if a != b:
                    self.assertEqual(sum(row.index(a) < row.index(b) for row in orders), 5)
        with self.assertRaises(ValueError):
            list(engine_orders(engines, 9, random.Random(42), True))
        # If position alone changes the ratio, resampling individual rounds
        # creates variable medians while every complete pair has median 1.
        self.assertEqual(ratio_interval([.5, 1.5] * 5, True), [1., 1.])
        self.assertEqual(ratio_interval([.5, 1.5] * 5, False), [.5, 1.5])


if __name__ == "__main__":
    unittest.main()
