"""Contract and failure tests for validate, without starting CARLA or Blender."""

from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
MODULE = importlib.util.spec_from_file_location("pipeline_entry_validate", ROOT / "pipeline/run.py")
PIPELINE = importlib.util.module_from_spec(MODULE)
MODULE.loader.exec_module(PIPELINE)

from analyze_transfer_map import plan_cases
from map_manifest import file_identity, write_manifest
from pipeline_contract import MODES, scenario_config
from validate_pipeline import ValidationFailure, ValidationRun, check_options, checkpoint_hints
from experimental_map_validation import profile_key

OSM = """<osm version="0.6"><bounds minlat="52.9" minlon="9.9" maxlat="53.1" maxlon="10.1"/>
<node id="1" lat="53" lon="10"/>
<node id="2" lat="53" lon="10.001"/><way id="3"><nd ref="1"/><nd ref="2"/>
<tag k="highway" v="residential"/></way></osm>"""


class ValidationTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.source=self.root/"source.osm"
        self.source.write_text(OSM)
        self.options=scenario_config(mode="validate",osm_input=str(self.source),identity=None,vehicle_count=4)
        self.options["validation"]=dict(profile="static",shoulders=False)
        self.options["validation_budget"].update(max_trials=0,max_repeats=0)

    def invoke(self, preflight_only=False):
        path=self.root/"scenario.json"
        write_manifest(path,self.options)
        code,output=PIPELINE.run(path,self.root/"runs",preflight_only=preflight_only)
        return code,output,json.loads((output/"run_manifest.json").read_text())

    def test_validate_dispatch_preserves_input_snapshot_and_phase_order(self):
        code,out,result=self.invoke(preflight_only=True)
        self.assertEqual(code,0)
        self.assertEqual(result["mode"],"validate")
        self.assertEqual(result["execution_scope"],"validation_preflight")
        self.assertEqual(list(result["phases"]),list(MODES["validate"]))
        self.assertEqual(result["phases"]["input"]["status"],"passed")
        self.assertEqual(result["phases"]["carla_init"]["status"],"skipped")
        self.assertEqual(result["inputs"]["scenario"],file_identity(out/"configuration_input.json",out))
        self.assertEqual(result["inputs"]["osm"],file_identity(self.source))

    def test_invalid_or_missing_osm_never_converts(self):
        with patch.object(ValidationRun,"convert") as convert:
            for content,expected in (("<osm><way","invalid_osm"),(None,"missing_artifact")):
                if content is None:
                    self.source.unlink()
                else:
                    self.source.write_text(content)
                code,out,data=self.invoke()
                self.assertEqual(code,2)
                self.assertEqual(data["phases"]["input"]["error"]["code"],expected)
                self.assertEqual(data["phases"]["convert"]["status"],"blocked")
                self.assertTrue((out/"validation/failure.md").is_file())
            convert.assert_not_called()

    def test_failed_conversion_keeps_archive_and_prevents_launch(self):
        failure=RuntimeError("test conversion")
        with (patch.object(ValidationRun,"convert",side_effect=failure),
              patch.object(ValidationRun,"static_world") as static):
            code,out,data=self.invoke()
        self.assertEqual(code,3)
        self.assertEqual(data["phases"]["convert"]["error"]["code"],"conversion_failed")
        self.assertEqual(data["phases"]["mobility_tests"]["blocked_by"],"convert")
        self.assertEqual((out/"map/map.osm").read_bytes(),self.source.read_bytes())
        self.assertTrue(data["outputs"]["archive"])
        static.assert_not_called()

    def test_startup_timeout_is_technical_and_blocks_dependents(self):
        with (patch.object(ValidationRun,"convert"),patch.object(ValidationRun,"scene"),
              patch.object(ValidationRun,"map_manifest"),
              patch.object(ValidationRun,"static_world",side_effect=ValidationFailure("carla_startup_timeout","test watchdog")),
              patch.object(ValidationRun,"run_mobility") as mobility):
            code,_,data=self.invoke()
        self.assertEqual(code,3)
        self.assertEqual(data["outcome"],"technical_failure")
        self.assertEqual(data["phases"]["topology"]["blocked_by"],"carla_init")
        self.assertEqual(data["phases"]["carla_init"]["error"]["code"],"carla_startup_timeout")
        mobility.assert_not_called()

    def test_profile_budget_and_recovery(self):
        check_options(self.options)
        self.options["validation"].update(profile="bounded_mobility",step_s=.1)
        self.options["validation_budget"].update(max_trials=2,max_repeats=1)
        check_options(self.options)
        for settings in (dict(max_trials=13,max_repeats=4),dict(max_trials=1,max_repeats=1)):
            cfg=deepcopy(self.options)
            cfg["validation_budget"].update(settings)
            with self.assertRaisesRegex(ValidationFailure,"eight discovery"):
                check_options(cfg)
        self.options["validation"]["recovery"]=True
        with self.assertRaisesRegex(ValidationFailure,"Recovery"):
            check_options(self.options)

    def test_foreign_checkpoint_is_rejected_before_learning(self):
        p=self.root/"evidence.json"
        profile=dict(identity={"xodr_sha256":"a"*64},step_s=.05)
        value=dict(schema_version=1,profile=profile,profile_sha256=profile_key(profile),edges={},
                   excluded_edges=[])
        write_manifest(p,value)
        ref=file_identity(p)
        with self.assertRaises(ValidationFailure) as error:
            checkpoint_hints(self.root,ref,{"xodr_sha256":"b"*64},{"step_s":.05})
        self.assertEqual(error.exception.code,"incompatible_hash")
        self.assertEqual(checkpoint_hints(self.root,ref,profile["identity"],{"step_s":.05}),(set(),set()))
        value["excluded_edges"]=["a>b"]
        write_manifest(p,value)
        with self.assertRaisesRegex(ValidationFailure,"lack"):
            checkpoint_hints(self.root,file_identity(p),profile["identity"],{"step_s":.05})

    def test_reassessment_no_simulation_or_v2x_admission_for_uninvestigated_fleet(self):
        self.options["map"]["identity"]={"osm":file_identity(self.source)["sha256"],"xodr":"b"*64,"scene":"c"*64}
        catalog=self.root/"catalog.json"
        write_manifest(catalog,{"identity":self.options["map"]["identity"]})
        self.options["validation"].update(profile="evidence_reassessment",catalog=file_identity(catalog))
        self.options["vehicle_count"]=8
        inventory=dict(identity=self.options["map"]["identity"],map_name="Test map",
                       static=dict(status="statically_suitable"),coordinates=dict(status="not_investigated"),
                       cases=[],observations={},issues=[])
        def archived(run):
            run.inventory=inventory
        with (patch.object(PIPELINE,"ROOT",self.root),
              patch.object(ValidationRun,"archived",archived),
              patch.object(ValidationRun,"run_mobility") as mobility,
              patch.object(ValidationRun,"convert") as convert):
            # Supply only the metadata that make_requests normally reads from a real catalog.
            cat=dict(identity=self.options["map"]["identity"],files={"osm":file_identity(self.source)})
            write_manifest(catalog,cat)
            self.options["validation"]["catalog"]=file_identity(catalog)
            code,out,manifest=self.invoke()
        self.assertEqual(code,0)
        decision=json.loads((out/"validation/suitability.json").read_text())
        self.assertFalse(decision["fresh_v2x_admission"])
        self.assertIn("exact_mobility_configuration",decision["requested"]["missing"])
        self.assertEqual(manifest["attempted_trials"],0)
        mobility.assert_not_called()
        convert.assert_not_called()

    def test_reproducible_frozen_plan_from_empty_evidence(self):
        lanes={k:dict(junction=-1,geometry_types=["line"],road_types=[],start_s=0,end_s=80)
               for k in ("a","b","c")}
        edges={"a>b":dict(source="a",target="b",geometric_features=["radius"]),
               "b>c":dict(source="b",target="c",geometric_features=[])}
        candidates={key:dict(eligible=True,position_m=[i*80,0,0],spawn=[i,-1,4.4])
                    for i,key in enumerate(lanes)}
        graph=dict(lanes=lanes,edges=edges,assessment=dict(candidates=candidates,
                   policies={"baseline":{"strong_components":[["a"],["b"],["c"]]}}))
        one=plan_cases(graph,{"xodr_sha256":"a"*64},seed=47,limit=1)
        self.assertEqual(one,plan_cases(graph,{"xodr_sha256":"a"*64},seed=47,limit=1))
        self.assertEqual(len(one["discovery"]),1)
        self.assertFalse(one["recovery"])
        self.assertFalse(one["executed"])


if __name__=="__main__":
    unittest.main()
