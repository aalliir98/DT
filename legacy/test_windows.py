import unittest
import numpy as np
from gym.data.Create_dateset import create_test_trajectories


class TestWindows(unittest.TestCase):
    def setUp(self):
        self.traj = dict(observations=np.arange(14).reshape(7, 2),
                         rewards=np.arange(7), optimum=[0])

    def test_alignment(self):
        batch = create_test_trajectories(3, [self.traj])
        self.assertEqual(sorted(x["sampled_trajectories"][1] for x in batch), [3, 4])
        for sample in batch:
            traj, end = sample["sampled_trajectories"]
            np.testing.assert_array_equal(sample["observations"], traj["observations"][end-3:end])
            np.testing.assert_array_equal(sample["rtg"], -traj["rewards"][end-3:end])
            self.assertEqual(len(traj["observations"][end:end+3]), 3)

    def test_limits(self):
        self.assertEqual(create_test_trajectories(4, [self.traj]), [])
        self.assertEqual(len(create_test_trajectories(2, [self.traj], 1)), 1)

    def test_invalid_run(self):
        self.traj["rewards"] = [1]
        with self.assertRaises(ValueError):
            create_test_trajectories(2, [self.traj])


if __name__ == "__main__":
    unittest.main()
