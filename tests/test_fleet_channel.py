import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"sionna"))
from channel_metrics import C_M_S, FREQUENCY_HZ
from communication_scenario import DirectedLink, FleetScenario, stationary_endpoint
from fleet_channel import SolverResult, csv_position, evaluate_frame, row_index


FRAME = dict(world_id=11,frame=42,elapsed_s=2.1,simulation_time_s=4.2)
LINKS = (DirectedLink("a","rsu"),DirectedLink("b","rsu"),DirectedLink("a","b"))
ENDS = {key:stationary_endpoint(point) for key,point in
        {"a":[0,0,0],"b":[10,0,0],"rsu":[100,0,0]}.items()}


def solver(tx,rx,_):
    tx_ids,rx_ids = tuple(reversed(tx)),tuple(reversed(rx))
    shape = (len(rx),len(tx),3)
    real = np.full((len(rx),1,len(tx),1,3),np.nan)
    imag = real.copy()
    delays = np.full(shape,-1.)
    valid = np.zeros(shape,dtype=bool)
    interactions = np.zeros((2,*shape),dtype=int)
    for i,receiver in enumerate(rx_ids):
        for j,sender in enumerate(tx_ids):
            if receiver == sender:
                continue
            distance = math.dist(tx[sender],rx[receiver])
            count = 2 if sender == "a" else 1
            if receiver == "b":
                count = 0
            for k in range(count):
                real[i,0,j,0,k] = .01/distance
                imag[i,0,j,0,k] = 0.
                delays[i,j,k] = (distance+k)/C_M_S
                valid[i,j,k] = True
                interactions[0,i,j,k] = k
    paths = SimpleNamespace(a=(real,imag),tau=delays,valid=valid,interactions=interactions,synthetic_array=True)
    return SolverResult(paths,tx_ids,rx_ids)


class FleetTests(unittest.TestCase):
    def test_archived_and_new_csv_positions(self):
        self.assertEqual(csv_position("(1, 2, 3)"),(1,2,3))
        self.assertEqual(csv_position("[1, 2, 3]"),(1,2,3))
        for invalid in ("[1, 2]","[[1, 2, 3]]","(1e999, 2, 3)"):
            with self.assertRaises(ValueError):
                csv_position(invalid)

    def test_config_uses_ordered_distinct_directed_links(self):
        antenna = {"pattern":"iso"}
        spec = dict(links=[["a","rsu"],["a","b"],["rsu","b"]],stationary_artifacts={"rsu":"position"},
                    frequency_hz=FREQUENCY_HZ,antenna=antenna)
        config = dict(rate_hz=5,scenario=spec,artifacts={"position":{}})
        scenario = FleetScenario.from_config(config,["a","b","c","d","e"],antenna)
        self.assertEqual([link.id for link in scenario.links],["a->rsu","a->b","rsu->b"])
        spec["links"].append(["a","rsu"])
        with self.assertRaises(ValueError):
            FleetScenario.from_config(config,["a","b"],antenna)

    def test_axis_mapping_masks_path_counts_and_timing(self):
        rows,work = evaluate_frame(FRAME,ENDS,LINKS,solver,{},"batch")
        self.assertEqual(work["calls"][0]["tx_ids"],("b","a"))
        self.assertEqual(work["calls"][0]["rx_ids"],("b","rsu"))
        self.assertEqual([row["num_paths"] for row in rows],[2,1,0])
        self.assertEqual([row["direct_paths"] for row in rows],[1,1,0])
        self.assertEqual([row["indirect_paths"] for row in rows],[1,0,0])
        self.assertAlmostEqual(rows[0]["total_gain"],2*(.01/100)**2)
        self.assertAlmostEqual(rows[1]["total_gain"],(.01/90)**2)
        self.assertEqual(rows[2]["status"],"no_paths")
        self.assertIsNone(rows[2]["pathloss_db"])
        self.assertTrue(all(row["frame"]==42 and row["rt_wall_s"] is None for row in rows))
        self.assertEqual(work["solver_calls"],1)
        self.assertEqual(work["solver_wall_s"],work["calls"][0]["wall_s"])
        independent,separate = evaluate_frame(FRAME,ENDS,LINKS,solver,{},"separate")
        self.assertEqual(rows,independent)
        self.assertEqual(separate["solver_calls"],3)

    def test_invalid_missing_solver_errors_and_empty_frames(self):
        endpoints = dict(ENDS,b=dict(status="missing_road_mesh",antenna=(10,0,0)))
        rows,work = evaluate_frame(FRAME,endpoints,LINKS,solver,{},"batch")
        self.assertEqual([row["status"] for row in rows],["ok","invalid_geometry","invalid_geometry"])
        self.assertEqual(work["calls"][0]["tx_ids"],("a",))
        self.assertIsNone(rows[1]["fspl_db"])
        rows,work = evaluate_frame(FRAME,{"a":{"status":"invalid_pose","antenna":None}},
                                    LINKS,solver,{},"batch")
        self.assertEqual([row["status"] for row in rows],["missing_endpoint"]*3)
        self.assertEqual(work["solver_calls"],0)
        rows,_ = evaluate_frame(FRAME,dict(ENDS,b={"status":"invalid_pose","antenna":None}),
                                LINKS,solver,{},"batch")
        self.assertEqual(rows[1]["status"],"invalid_input")
        def broken(*_):
            raise RuntimeError("controlled failure")
        rows,work = evaluate_frame(FRAME,endpoints,LINKS,broken,{},"batch")
        self.assertEqual([row["status"] for row in rows],["solver_error","invalid_geometry","invalid_geometry"])
        self.assertEqual(work["solver_calls"],1)

    def test_reject_conflicting_axis_inventory_and_duplicate_rows(self):
        def wrong(tx,rx,settings):
            output = solver(tx,rx,settings)
            return SolverResult(output.paths,("a","a"),output.rx_ids)
        rows,_ = evaluate_frame(FRAME,ENDS,LINKS,wrong,{},"batch")
        self.assertTrue(all(row["status"]=="solver_error" for row in rows))
        self.assertEqual(len(row_index(rows)),3)
        with self.assertRaises(ValueError):
            row_index([*rows,rows[0]])
        with self.assertRaises(ValueError):
            evaluate_frame(FRAME,ENDS,[*LINKS,LINKS[0]],solver,{},"batch")


if __name__ == "__main__":
    unittest.main()
