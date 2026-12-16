"""CPU checks for the shared replay entry point and output contract."""

from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "pipeline/run.py"
MODULE = importlib.util.spec_from_file_location("pipeline_entry", SCRIPT)
PIPELINE = importlib.util.module_from_spec(MODULE)
MODULE.loader.exec_module(PIPELINE)

from channel_metrics import free_space_pathloss_db
from communication_scenario import DirectedLink
from link_visualization import Palette, build_states
from pipeline_contract import new_manifest, record_phase
from replay_statistics import TOLERANCES, checked_index, compare_channels, summary


def reference(name="a1"):
    return json.loads((ROOT / f"configs/scenarios/june_{name}_replay.json").read_text())


def channel(frame, status="ok"):
    row = dict(frame=frame, world_id=90, elapsed_s=(frame-11)*.05, simulation_time_s=frame*.05,
               tx_id="a", rx_id="b", link_id="a->b", tx_position_m="[0, 0, 0]",
               rx_position_m="[10, 0, 0]", geometry_tx="ok", geometry_rx="ok", status=status,
               connection="direct", direct_path=True, fspl_db=free_space_pathloss_db(10, 5.9e9),
               distance_m=10., pathloss_db=80., num_paths=1, total_gain=1e-8,
               earliest_delay_ns=33.4, mean_delay_ns=33.4, rms_delay_spread_ns=0.)
    if status != "ok":
        row.update(connection="", direct_path="", pathloss_db="", num_paths=0, total_gain="",
                   earliest_delay_ns="", mean_delay_ns="", rms_delay_spread_ns="")
    return row


class EntryPointTests(unittest.TestCase):
    def invoke(self, content, parent):
        config = parent / "input.json"
        config.write_text(content)
        process = subprocess.run([sys.executable, SCRIPT, config, "--results", parent / "runs"],
                                 capture_output=True, text=True, timeout=15)
        out = Path(process.stdout.strip())
        return process.returncode, out, json.loads((out / "run_manifest.json").read_text())

    def test_isolated_failures_and_missing_simulation_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for value, expected in ((None, "invalid_configuration"),
                                    ("simulate", "invalid_configuration")):
                config = reference()
                if value:
                    config["mode"] = value
                code, out, report = self.invoke(json.dumps(config) if value else "{[", root)
                self.assertEqual((code, report["status"]), (2, "rejected"))
                self.assertEqual(report["phases"]["configuration"]["error"]["code"], expected)
                self.assertEqual(report["inputs"]["scenario"]["path"], "configuration_input.json")
                self.assertFalse((out / "channels/channel.csv").exists())
            self.assertEqual(len(list((root / "runs").iterdir())), 2)

    def test_hash_mutation_and_missing_input_stop_before_gpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for mode in ("hash", "missing"):
                config = reference()
                if mode == "hash":
                    config["replay"]["catalog"]["sha256"] = "0"*64
                else:
                    config["replay"]["catalog"]["path"] = "results/missing-catalog-for-test.json"
                code, out, report = self.invoke(json.dumps(config), root)
                self.assertEqual((code, report["outcome"]), (2, "rejected"))
                self.assertEqual(report["phases"]["channels"]["status"], "blocked")
                self.assertFalse((out / "validation/software.json").exists())

    def test_reference_configuration_sizes_and_roles(self):
        for name, count, links in (("a1", 2, 1), ("f1", 4, 4), ("e1", 8, 8)):
            cfg = reference(name)
            PIPELINE.validate_config(cfg)
            self.assertEqual(cfg["vehicle_count"], count)
            self.assertEqual(len(cfg["radio"]["links"]), links)
            self.assertEqual(cfg["replay"]["comparison_tolerances"], TOLERANCES)
            self.assertEqual(cfg["radio"]["rsu"] is None, name == "a1")
            self.assertFalse(cfg["outputs"]["radio_map"]["enabled"])

    def test_failed_phase_keeps_completed_artifacts_and_blocks_dependents(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.json"
            m = new_manifest(reference(), {})
            with self.assertRaises(ValueError):
                record_phase(path, m, "channels", "running")
            record_phase(path, m, "eligibility", "passed", artifacts={"evidence.json": {"sha256": "a"*64}})
            record_phase(path, m, "recording", "failed", error_code="incompatible_hash")
            saved = json.loads(path.read_text())
            self.assertEqual(saved["phases"]["channels"]["blocked_by"], "recording")
            self.assertIn("evidence.json", saved["outputs"]["eligibility"])

    def test_optional_failure_does_not_block_independent_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.json"
            m = new_manifest(reference("e1"), {})
            for phase in m["phases"]:
                if phase == "video":
                    record_phase(path, m, phase, "failed", error_code="optional_output_unavailable", optional=True)
                else:
                    record_phase(path, m, phase, "passed")
            self.assertEqual(m["phases"]["radio_map"]["status"], "passed")
            self.assertEqual(m["outcome"], "limited_success")

    def test_unavailable_evidence_prevents_worker_call(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(PIPELINE, "worker") as worker:
            root = Path(tmp)
            path = root / "input.json"
            path.write_text(json.dumps(reference()))
            failure = PIPELINE.PhaseFailure("insufficient_mobility", "No matching recording")
            with patch.object(PIPELINE, "preflight", side_effect=failure):
                code, out = PIPELINE.run(path, root / "runs")
            worker.assert_not_called()
            self.assertEqual(code, 2)
            self.assertFalse((out / "channels/channel.csv").exists())

    def test_worker_order_and_partial_products_with_mocked_gpu(self):
        cfg = reference("e1")
        cfg["outputs"]["radio_map"]["enabled"] = True
        cfg["outputs"]["video"]["enabled"] = True
        identities = {name: {"path": "recorded", "sha256": "a"*64} for name in
                      ("frames", "transform", "wp4_validation", "antenna_measurement")}
        station = {"position": [1., 2., 3.]}
        resolved = dict(inputs=identities, adapter={}, stations={"rsu1": station}, reference_profile=True)
        cfg["mobility"]["seconds"] = .05
        vehicles = {car["id"]: {} for car in cfg["mobility"]["vehicles"]}
        input_data = (None, None, None, None, [{"frame": 7}], [(vehicles, {})])
        software = dict(software={}, available_ram_kib=32*1024**2, disk_free_bytes=2*1024**3,
                        gpus=[{"free_mib": 4096}])
        successes = dict(measurements={}, code=None, detail=None, exit_code=0)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "input.json"
            path.write_text(json.dumps(cfg))
            for expected, worker_results in ((4, [successes]*4),
                                             (3, [successes, dict(successes, exit_code=2)])):
                with (patch.object(PIPELINE, "preflight", return_value=deepcopy(resolved)),
                      patch.object(PIPELINE, "load_inputs", return_value=input_data),
                      patch.object(PIPELINE, "software_preflight", return_value=software),
                      patch.object(PIPELINE, "validate_statistics",
                                   return_value={"global_statistics": {"rows": 8}}),
                      patch.object(PIPELINE, "prepare_video", side_effect=ValueError("Capture missing")),
                      patch.object(PIPELINE, "resolved_refs", return_value=identities),
                      patch.object(PIPELINE, "worker", side_effect=worker_results) as worker):
                    code, out = PIPELINE.run(path, root / "runs")
                report = json.loads((out / "run_manifest.json").read_text())
                self.assertEqual(code, expected)
                phases = [call.args[0] for call in worker.call_args_list]
                self.assertTrue((out / "geometry/rsu.json").exists())
                if expected == 4:
                    self.assertEqual(phases, ["geometry", "channels", "visualization", "radio_map"])
                    self.assertEqual(report["phases"]["video"]["status"], "optional_failed")
                    self.assertEqual(json.loads((out / "radio_map/inputs.json").read_text()), identities)
                else:
                    self.assertEqual(phases, ["geometry", "channels"])
                    self.assertEqual(report["phases"]["radio_map"]["blocked_by"], "channels")


class ReplayOutputTests(unittest.TestCase):
    def test_statistics_only_pair_valid_outputs(self):
        result = summary([channel(11), channel(15, "no_paths")], 2)
        self.assertEqual((result["valid_fspl"], result["valid_sionna"], result["comparable_pairs"]), (2, 1, 1))
        self.assertEqual(result["no_paths"], 1)
        self.assertEqual(result["fractions_of_expected"]["no_paths"], .5)

    def test_frame_link_product_and_comparison(self):
        rows = [channel(11), channel(15, "no_paths")]
        def check(data):
            return checked_index(data, rows, [("a", "b")], frequency_hz=5.9e9, fspl=free_space_pathloss_db)
        self.assertEqual(len(check(rows)), 2)
        for data in (rows[:1], rows + rows, [dict(rows[0], rx_id="x"), rows[1]]):
            with self.assertRaises(ValueError):
                check(data)
        moved = deepcopy(rows)
        moved[0]["pathloss_db"] += .021
        self.assertFalse(compare_channels(moved, rows, TOLERANCES)["passed"])

    def test_moving_receiver_invalidates_held_values_for_both_models(self):
        frames = [channel(number) for number in range(11, 15)]
        poses = {(f["frame"], actor): dict(position_sionna_m=(0, 1, 2), geometry="ok")
                 for f in frames for actor in ("a", "b")}
        poses[(12, "b")]["geometry"] = "missing_road_mesh"
        states = list(build_states("test", frames, poses, {}, [DirectedLink("a", "b")],
                                   [channel(11)], 5, Palette()))
        self.assertEqual(len(states), 8)
        self.assertEqual({row["rsu_id"] for row in states}, {None})
        self.assertEqual({row["receiver_id"] for row in states}, {"b"})
        self.assertEqual({row["status"] for row in states if row["frame"] == 12}, {"invalid_geometry"})
        self.assertEqual({row["timing"] for row in states if row["frame"] == 12}, {"held"})


if __name__ == "__main__":
    unittest.main()
