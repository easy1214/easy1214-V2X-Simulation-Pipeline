"""Radio-map geometry, loss and complete numerical exports."""

import csv
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"sionna"))
from channel_metrics import free_space_pathloss_db
from link_visualization import Palette
from radio_map_grid import Grid, aggregate, combine, export_csv, free_space, validate_station_binding


class RadioMapTests(unittest.TestCase):
    def test_reference_station_must_match_scene_and_radio_configuration(self):
        ids = {"osm":"o","xodr":"x","scene":"s"}
        station = {"identities":ids,"antenna":[5,6,7]}
        antenna = {"pattern":"iso","polarization":"V"}
        wp7 = dict(stations={"rsu1":station},stage="completed",identities=ids,frequency_hz=5.9e9,antenna=antenna)
        validate_station_binding(station,wp7,ids,antenna)
        for bad in (dict(station,antenna=[5,6,8]),dict(station,identities=dict(ids,scene="other"))):
            with self.assertRaises(ValueError):
                validate_station_binding(bad,wp7,ids,antenna)
        with self.assertRaises(ValueError):
            validate_station_binding(station,dict(wp7,frequency_hz=59e9),ids,antenna)

    def test_horizontal_orientation_and_center_axes(self):
        grid = Grid((-10,10,-10,5),5,2)
        self.assertEqual(grid.shape,(3,4))
        np.testing.assert_equal(grid.centers()[0,0],[-7.5,2,7.5])
        np.testing.assert_equal(grid.centers()[2,3],[7.5,2,-2.5])
        self.assertEqual(grid.arguments["orientation"],(0,0,-math.pi/2))
        self.assertEqual(grid.locate(-7.5,-7.5),(0,0))
        self.assertIsNone(grid.locate(10,0))
        with self.assertRaises(ValueError):
            Grid((-10,11,-10,5),5,2)

    def test_tensor_alignment_refuses_flipped_rows_and_multiple_senders(self):
        grid = Grid((-10,10,-10,5),5,2)
        xyz = grid.centers()
        values = np.arange(12).reshape(1,3,4)
        np.testing.assert_equal(grid.check_solver_tensors(xyz,values),values[0])
        for centers,gain in ((xyz[::-1],values),(xyz,np.repeat(values,2,axis=0))):
            with self.assertRaises(ValueError):
                grid.check_solver_tensors(centers,gain)

    def test_fspl_uses_3d_distance_and_no_surrogate_for_invalid_distance(self):
        distance,gain,loss,valid = free_space(np.array([[0,0,0],[0,3,4],[0,np.nan,0]]),[0,0,0])
        self.assertEqual(distance[1],5)
        self.assertAlmostEqual(loss[1],free_space_pathloss_db(5),places=11)
        self.assertAlmostEqual(-10*math.log10(gain[1]),loss[1])
        np.testing.assert_equal(valid,[False,True,False])
        self.assertTrue(np.isnan(loss[0]))

    def test_statuses_delta_and_classes(self):
        gain = np.array([1e-8,0.,1e-7,np.nan,-1])
        state,db = combine(gain,[False,False,True,False,False])
        np.testing.assert_equal(state,["positive","zero","excluded","technical_error","technical_error"])
        self.assertAlmostEqual((db-90)[0],-10)
        self.assertTrue(np.isnan(db[1:]).all())
        self.assertEqual(Palette().classify("valid",db[0]),"green")

    def test_common_area_averages_linear_gain_and_serializes_full_grid(self):
        g = np.arange(16.).reshape(4,4)
        np.testing.assert_equal(aggregate(g,5,10),[[2.5,4.5],[10.5,12.5]])
        grid = Grid((0,10,0,10),5,2)
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)/"map.csv"
            export_csv(p,grid,{"loss_db":np.array([[85.,np.nan],[100.,110.]])})
            with p.open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows),4)
            self.assertEqual(rows[1]["loss_db"],"")
            self.assertEqual((rows[3]["row"],rows[3]["column"],rows[3]["north_m"]),("1","1","7.5"))


if __name__=="__main__":
    unittest.main()
