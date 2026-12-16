"""Time, identity and model policies independent of rendering and simulation."""

import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"sionna"))
from communication_scenario import DirectedLink
from link_visualization import Palette, build_states, model_value

LINKS = (DirectedLink("a","rsu"),DirectedLink("b","rsu"),DirectedLink("c","rsu"))
FRAMES = [dict(world_id=3,frame=i,elapsed_s=(i-100)*.05,simulation_time_s=i*.05)
          for i in range(100,111)]
POSES = {(f["frame"],link.tx):dict(geometry="ok",position_sionna_m=(f["frame"],j,0))
         for f in FRAMES for j,link in enumerate(LINKS)}
RSU = {"rsu":dict(ground=(0,0,0),antenna=(0,6,0),
                  ground_carla_road_equivalent=(5,0,0),antenna_carla_road_equivalent=(5,0,6))}


def sample(frame,link=LINKS[0],**fields):
    return dict(FRAMES[frame-100],tx_id=link.tx,rx_id=link.rx,link_id=link.id,status="ok",
                geometry_tx="ok",geometry_rx="ok",fspl_db=85,pathloss_db=110) | fields


def states(channels,poses=POSES,links=LINKS[:1]):
    return {(r["frame"],r["link_id"],r["model"]):r
            for r in build_states("test",FRAMES,poses,RSU,links,channels,5,Palette())}


class VisualizationTests(unittest.TestCase):
    def test_inclusive_thresholds(self):
        palette=Palette()
        for value,color in ((math.nextafter(85,0),"green"),(85,"green"),(math.nextafter(85,100),"orange"),
                            (math.nextafter(100,85),"orange"),(100,"orange"),(math.nextafter(100,101),"red")):
            self.assertEqual(palette.classify("valid",value),color)
        self.assertEqual(Palette(80,90).classify("valid",85),"orange")
        with self.assertRaises(ValueError):
            Palette(100,85)

    def test_model_specific_status(self):
        row=sample(100,status="no_paths",pathloss_db=None)
        self.assertEqual(model_value("fspl",row),("valid",85.))
        self.assertEqual(model_value("sionna_rt",row),("no_paths",None))
        self.assertEqual(Palette().classify("no_paths"),"black")
        error=sample(100,status="solver_error")
        self.assertEqual(model_value("sionna_rt",error),("solver_error",None))
        self.assertEqual(model_value("fspl",error),("valid",85.))
        for v in (None,"",math.nan,math.inf,-math.inf):
            self.assertEqual(model_value("fspl",sample(100,fspl_db=v)),("invalid_value",None))
            self.assertEqual(Palette().classify("valid",v),"gray")
        for model in ("fspl","sionna_rt"):
            self.assertEqual(model_value(model,sample(100,geometry_rx="missing_vehicle")),
                             ("missing_endpoint",None))

    def test_hold_expiry_and_no_future_values(self):
        out=states([sample(100),sample(108,pathloss_db=80)])
        first,held,missing,stale,next_value=[out[f,"a->rsu","sionna_rt"] for f in (100,103,104,107,108)]
        self.assertEqual((first["timing"],held["timing"],held["age_frames"]),("sampled","held",3))
        self.assertEqual((missing["status"],stale["status"],stale["source_channel_frame"]),
                         ("missing_sample","stale",100))
        self.assertIsNone(stale["pathloss_db"])
        self.assertEqual(next_value["pathloss_db"],80)
        initial=states([sample(104)])
        self.assertIsNone(initial[103,"a->rsu","sionna_rt"]["source_channel_frame"])
        self.assertEqual(initial[103,"a->rsu","sionna_rt"]["status"],"missing_sample")

    def test_current_geometry_overrides_hold_for_both_models(self):
        poses=POSES | {(102,"a"):dict(geometry="missing_road_mesh",position_sionna_m=(102,0,0))}
        out=states([sample(100),sample(104)],poses)
        for model in ("fspl","sionna_rt"):
            row=out[102,"a->rsu",model]
            self.assertEqual((row["timing"],row["status"],row["color_class"]),("held","invalid_geometry","gray"))
            self.assertIsNone(row["pathloss_db"])
            self.assertEqual(out[103,"a->rsu",model]["status"],"valid")
        missing=POSES.copy()
        del missing[103,"a"]
        self.assertEqual(states([sample(100)],missing)[103,"a->rsu","fspl"]["status"],"missing_endpoint")

    def test_identity_order_and_complete_product(self):
        channels=[sample(f,link) for f in (100,104,108) for link in LINKS]
        out=states(channels,links=LINKS)
        self.assertEqual(out,states(list(reversed(channels)),links=tuple(reversed(LINKS))))
        self.assertEqual(len(out),len(FRAMES)*3*2)
        for frame in FRAMES:
            for link in LINKS:
                a,b=(out[frame["frame"],link.id,model] for model in ("sionna_rt","fspl"))
                self.assertEqual(a["position_sionna_m"],b["position_sionna_m"])
                self.assertEqual(a["rsu_antenna_sionna_m"],b["rsu_antenna_sionna_m"])
        for rows in ([sample(100),sample(100)],[sample(101)],[sample(100,tx_id="x")],
                     [sample(100,world_id=99)],[sample(100,elapsed_s=2)]):
            with self.assertRaises(ValueError):
                states(rows)


if __name__=="__main__":
    unittest.main()
