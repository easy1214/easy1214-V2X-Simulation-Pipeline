import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sionna"))
from channel_metrics import (
    C_M_S, FREQUENCY_HZ, InvalidChannelInput, antenna_distance, free_space_pathloss_db,
    path_metrics, power_gain_db, sionna_indirect_path_indices, sionna_link_metrics,
)


class ChannelMetricsTests(unittest.TestCase):
    def test_empty_and_fully_masked_links_have_no_path_delay_or_loss(self):
        for real, imag, tau, mask in (
            ([], [], [], np.array([], dtype=bool)),
            ([math.nan], [math.inf], [-1], [False]),
        ):
            m = path_metrics(real, imag, tau, mask)
            self.assertEqual((m.status, m.num_paths, m.total_gain), ("no_paths", 0, 0))
            self.assertIsNone(m.earliest_delay_s)
            self.assertIsNone(m.pathloss_db)
            self.assertIsNone(m.rms_delay_spread_s)

    def test_single_complex_path_masks_invalid_values_and_retains_index(self):
        m = path_metrics([float("nan"), .03], [float("inf"), .04], [-1, 7e-9], [False, True])
        self.assertEqual(m.status, "ok")
        self.assertEqual(m.num_paths, 1)
        self.assertEqual(m.paths[0].index, 1)
        self.assertAlmostEqual(m.total_gain, .0025)
        self.assertAlmostEqual(m.pathloss_db, 26.020599913279625)
        self.assertEqual(m.earliest_delay_s, 7e-9)
        self.assertEqual(m.mean_delay_s, 7e-9)
        self.assertEqual(m.rms_delay_spread_s, 0)

    def test_weighted_delay_independent_of_path_order(self):
        m = path_metrics([2, 1], [0, 0], [20e-9, 10e-9], [True, True])
        self.assertEqual(m.total_gain, 5)
        self.assertEqual(m.earliest_delay_s, 10e-9)
        self.assertAlmostEqual(m.mean_delay_s * 1e9, 18)
        self.assertAlmostEqual(m.rms_delay_spread_s * 1e9, 4)
        self.assertAlmostEqual(m.strongest_gain_db, 10*math.log10(4))
        same_delay = path_metrics([1, -1], [0, 0], [5e-9, 5e-9], [True, True])
        self.assertEqual(same_delay.total_gain, 2)
        self.assertEqual(same_delay.rms_delay_spread_s, 0)

    def test_invalid_valid_slot_and_incompatible_arrays(self):
        inputs = (
            ([1], [0], [-1], [True]),
            ([math.inf], [0], [0], [True]),
            ([0], [math.nan], [0], [True]),
            ([1], [0], [math.nan], [True]),
            ([1, 2], [0, 0], [0], [True]),
            ([[1]], [[0]], [[0]], [[True]]),
            ([1], [0], [0], [1]),
        )
        for values in inputs:
            with self.subTest(values=values), self.assertRaises(InvalidChannelInput):
                path_metrics(*values)

    def test_zero_gain_and_small_gain(self):
        m = path_metrics([0], [0], [1e-9], [True])
        self.assertEqual(m.status, "zero_gain")
        self.assertEqual(m.num_paths, 1)
        self.assertIsNone(m.mean_delay_s)
        self.assertIsNone(m.pathloss_db)
        self.assertAlmostEqual(path_metrics([1e-150], [0], [1e-9], [True]).pathloss_db, 3000)
        with self.assertRaises(FloatingPointError):
            path_metrics([1e-250], [0], [0], [True])
        with self.assertRaises(FloatingPointError):
            path_metrics([1e250], [0], [0], [True])

    def test_tensor_layout_and_device_link_selection(self):
        shape = (2, 1, 2, 1, 3)
        real = np.zeros(shape)
        real[1, 0, 0, 0] = [1, 2, .5]
        for synthetic in (True, False):
            delay = np.full((2, 2, 3) if synthetic else shape, -1.)
            key = (1, 0) if synthetic else (1, 0, 0, 0)
            delay[key] = [-1., 5e-9, 9e-9]
            paths = SimpleNamespace(a=(real, np.zeros(shape)), tau=delay, valid=(delay >= 0),
                                    synthetic_array=synthetic)
            self.assertEqual(sionna_link_metrics(paths).status, "no_paths")
            m = sionna_link_metrics(paths, rx_index=1)
            self.assertEqual([p.index for p in m.paths], [1, 2])
            self.assertEqual(m.total_gain, 4.25)
            with self.assertRaises(InvalidChannelInput):
                sionna_link_metrics(paths, rx_index=3)
            paths.valid = paths.valid[..., :-1]
            with self.assertRaises(InvalidChannelInput):
                sionna_link_metrics(paths)
        paths.a = (np.zeros((2, 2, 2, 1, 3)), np.zeros((2, 2, 2, 1, 3)))
        with self.assertRaises(InvalidChannelInput):
            sionna_link_metrics(paths)

    def test_free_space_and_distance(self):
        self.assertEqual(antenna_distance([0, 0, 0], [0, 3, 4]), 5)
        self.assertEqual(power_gain_db(.01), -20)
        d = 10
        expected = 20 * math.log10(4 * math.pi * d * FREQUENCY_HZ / C_M_S)
        self.assertAlmostEqual(free_space_pathloss_db(d), expected)
        self.assertAlmostEqual(free_space_pathloss_db(100) - expected, 20)
        for args in ((0, FREQUENCY_HZ), (1, math.inf)):
            with self.assertRaises(InvalidChannelInput):
                free_space_pathloss_db(*args)
        with self.assertRaises(InvalidChannelInput):
            antenna_distance([0, 0, 0], [0, 0, 0])


    def test_interactions_classify_only_valid_paths(self):
        coeff = np.ones((1, 1, 1, 1, 3))
        paths = SimpleNamespace(
            synthetic_array=True, a=(coeff, np.zeros_like(coeff)),
            tau=np.array([[[1e-9, 2e-9, -1.]]]),
            valid=np.array([[[True, True, False]]]),
            interactions=np.array([[[[0, 1, 1]]]]),
        )
        metrics = sionna_link_metrics(paths)
        self.assertEqual(sionna_indirect_path_indices(paths, metrics), {1})
        paths.interactions = paths.interactions[..., :-1]
        with self.assertRaises(InvalidChannelInput):
            sionna_indirect_path_indices(paths, metrics)


if __name__ == "__main__":
    unittest.main()
