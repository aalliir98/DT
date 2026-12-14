import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import ioh
import numpy as np
import torch

from optimizer_lab.data import K, read_run
from optimizer_lab.evaluate import rollout, paired_metrics, load_model
from optimizer_lab.model import TrajectoryTransformer
from optimizer_lab.policy import EliteTransformer, propose
from optimizer_lab.search import refine, feedback_search
from optimizer_lab.solve import read_prefix, solve
from optimizer_lab.train import window_loss

torch.set_num_threads(1)
MODELS = Path(__file__).resolve().parents[1] / "checkpoints"


def sphere(x):
    return (x*x).sum(axis=-1)


class TestLab(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1)
        self.x = np.random.default_rng(42).normal(size=(3, K, 10))
        self.h = np.dstack((self.x, sphere(self.x)))
        self.model = TrajectoryTransformer().eval()

    def test_prefix_does_not_read_future_or_optimum(self):
        lines = ["header", "Optimum,SECRET"]
        lines += [str(i*10) + ",1"*11 for i in range(1, K+1)]
        with TemporaryDirectory() as temp:
            path = Path(temp)/"run.csv"
            path.write_text("\n".join(lines + ["malformed future"]))
            self.assertEqual(read_prefix(path).shape, (50, 11))

    def test_malformed_budget(self):
        with self.assertRaises(ValueError):
            read_run(b"header\nOptimum,0\n" + (b"10" + b",1"*11+b"\n")*100)

    def test_teacher_only_updates_after_prediction(self):
        class Last(torch.nn.Module):
            def forward(self, history):
                return history[:, -1:] + 1
        recursive = rollout(Last(), self.x)
        teacher = rollout(Last(), self.x, self.x)
        np.testing.assert_allclose(teacher[:, 0], recursive[:, 0])
        np.testing.assert_allclose(teacher[:, 1], self.x[:, 0]+1, atol=1e-6)
        np.testing.assert_allclose(recursive[:, -1], self.x[:, -1]+K, atol=1e-5)

    def test_translation_and_scale(self):
        x = torch.tensor(self.x, dtype=torch.float32)
        torch.testing.assert_close(self.model(x*2+3), self.model(x)*2+3)

    def test_fitness_offset(self):
        policy = EliteTransformer().eval()
        shifted = self.h.copy()
        shifted[:, :, -1] += 1000
        np.testing.assert_allclose(propose(policy, self.h), propose(policy, shifted), atol=1e-5)

    def test_short_final_window_and_backprop(self):
        runs = torch.randn(3, 100, 10)
        loss = window_loss(self.model, runs, torch.tensor([0, 25, 49]))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(self.model.input.weight.grad.abs().sum().item(), 0)

    def test_budget_and_incumbent(self):
        for budget in (1, 2, 20, 21, 22, 50, 500):
            sizes = []

            def objective(x):
                sizes.append(len(x))
                return sphere(x)

            point, y = refine(objective, self.h, self.x[:, -1], budget)
            self.assertEqual(sum(sizes), budget*len(point))
            self.assertTrue((y <= self.h[:, :, -1].min(1)).all())
            np.testing.assert_allclose(sphere(point), y)

    def test_shipped_checkpoints(self):
        for algo in ("PSO", "DE", "ES", "CMAES"):
            _, saved = load_model(MODELS/f"{algo}.pt")
            self.assertEqual(len(saved["files"]), 12 if algo == "CMAES" else 24)
            for mode in ("learned", "direct", "recursive", "feedback"):
                point, value = solve(self.h[0], sphere, MODELS, algo, mode, 50)
                self.assertAlmostEqual(sphere(point), value)

    def test_feedback_stops_on_rejection_and_preserves_input(self):
        prefix = self.h.copy()
        def bad(memory):
            return np.full((len(memory), 10), 100.)
        _, values, counts = feedback_search(sphere, prefix, bad, 500, early_stop=True)
        np.testing.assert_array_equal(prefix, self.h)
        np.testing.assert_array_equal(counts, np.ones(3))
        np.testing.assert_allclose(values, prefix[:, :, -1].min(1))

    def test_feedback_counts_and_nonincreasing_best(self):
        sizes = []
        def objective(x):
            sizes.append(len(x))
            return sphere(x)
        _, costs = feedback_search(objective, self.h, lambda h: h[:, -1, :-1] / 2, 50)
        self.assertEqual(sum(sizes), 150)
        self.assertTrue((costs < self.h[:, :, -1].min(1)).all())

    def test_evaluator_on_known_objective(self):
        objective = ioh.get_problem(1, 9, 10)
        x = np.concatenate((self.x, self.x), 1)
        runs = np.dstack((x, objective(x.reshape(-1, 10)).reshape(3, 100)))
        metrics = paired_metrics(self.model, EliteTransformer().eval(), objective, runs)
        for key, values in metrics.items():
            self.assertEqual(len(values), 3)
            if key.startswith("gap_"):
                self.assertTrue((values <= metrics["gap_initial"]).all())


if __name__ == "__main__":
    unittest.main()
