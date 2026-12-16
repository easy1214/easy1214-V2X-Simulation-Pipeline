"""Regression tests for independent, map-bound mobility evidence."""

from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from run_transfer_mobility import read_rows
from frozen_transfer_campaign import check_attempt, resume_source
from map_manifest import file_identity, write_manifest
from pipeline_contract import PhaseFailure
from transfer_mobility_evidence import (campaign_decision, classify_trial, compare_rows, coverage, empty_checkpoint,
                                        finalize_status, learn, measured_transitions, network_change,
                                        repeat_choices, require_checkpoint, stops)

A,B,C = "503:0:-1","91:0:-1","144:0:-1"
AB,BC,CA = f"{A}>{B}",f"{B}>{C}",f"{C}>{A}"


def edges():
    return {f"{a}>{b}":dict(source=a,target=b,geometric_flags=[],geometric_features=[],
                           status="untested",mobility_status="untested",observations=[])
            for a,b in ((A,B),(B,C),(C,A))}


def row(i,key,position=None,*,loss=False,offset=0.,speed=8.):
    road,section,lane=map(int,key.split(":"))
    wp=dict(road_id=road,section_id=section,lane_id=lane,s=i*.4,width=3.)
    return dict(frame=200+i,elapsed_s=i*.05,simulation_time_s=10+i*.05,
                position=position or [i*.4,0.,0.],orientation_deg=[0.,0.,0.],speed_m_s=speed,
                exact_driving=None if loss else wp,reference_waypoint=wp,lateral_offset_m=offset,
                control={"brake":0.},raycasts={"vehicle_xy":{"hits":[] if loss else [{"label":"NONE"}]}})


def inventory():
    return dict(edges=edges(),lanes={k:dict(start_s=0,end_s=30,spawn_candidate=True,
                                          geometry_status="untested") for k in (A,B,C)},
                assessment={"minimum_capacity_m":500,"candidates":{k:dict(eligible=True,position_m=[0,0,0],
                                                      reachable_sections=3) for k in (A,B,C)}})


def attempt(name,category,*,failure=False,ambiguous=False):
    return dict(id=name,case=dict(id="planned_1",seed=451,spawn=[503,-1,5.]),
        summary=dict(category=category,status="failed" if category=="technical_error" else "completed",
                     attribution=dict(decision="isolated_transition" if failure and not ambiguous else "inconclusive",
                                      candidate_edge=AB if not ambiguous else None,
                                      candidates=[{"edge":AB,"time_s":.2}]),
                     section_station_ranges={A:[0.,8.,20]},observed_transitions=[{"id":AB}]))


class TransferMobilityTests(unittest.TestCase):
    def test_only_consecutive_exact_labels_prove_observed_edges(self):
        a,b,c = row(0,A),row(1,B),row(2,C)
        good,unknown=measured_transitions([a,b,c],edges())
        self.assertEqual([x["id"] for x in good],[AB,BC])
        self.assertFalse(unknown)
        missing=row(1,B,loss=True)
        self.assertEqual(measured_transitions([a,missing,c],edges()),([],[]))
        self.assertEqual(measured_transitions([a,c],edges()),([],[]))

    def test_classification_separates_route_miss_and_technical_fault(self):
        frames=[row(i,A if i<5 else B) for i in range(10)]
        plan=dict(seconds=.5,step_s=.05,minimum_distance_m=3.)
        case=dict(path=[A,B],target_edge=AB)
        report=dict(status="completed",collision_events=0)
        clean=classify_trial(frames,[],report,case,plan,edges())
        self.assertEqual(clean["category"],"success")
        missed=classify_trial(frames,[],report,dict(path=[B,C],target_edge=BC),plan,edges())
        self.assertEqual(missed["category"],"limited")
        fault=classify_trial(frames[:5],[],dict(report,status="failed",error="frame_watchdog"),case,plan,edges())
        self.assertEqual(fault["category"],"technical_error")
        self.assertEqual(fault["events"][-1]["error"],"frame_watchdog")

    def test_sustained_departure_and_unknown_cause_are_preserved(self):
        frames=[row(i,A if i<3 else B,loss=i>=4,offset=3. if i>=4 else 0.) for i in range(12)]
        report=dict(status="completed",collision_events=1,first_fall=dict(elapsed_s=.45,reference_waypoint=None))
        collision=dict(frame=204,simulation_time_s=10.2,other_actor_type="static.unknown")
        outcome=classify_trial(frames,[collision],report,dict(path=[A,B],target_edge=AB),
                               dict(seconds=.6,step_s=.05,minimum_distance_m=1),edges())
        self.assertEqual(outcome["category"],"mobility_error")
        self.assertEqual(outcome["attribution"]["decision"],"inconclusive")
        self.assertIn("no_vehicle_xy_ray_hit",[event["kind"] for event in outcome["events"]])
        self.assertIn("collision",outcome["physical_issues"])

    def test_watchdog_retains_fall_from_frames_without_classifying_the_edge(self):
        frames=[row(i,A if i<3 else B) for i in range(7)]
        frames[5].update(status="fall_detected",position=[2.,0.,-1.5])
        report=dict(status="failed",termination="frame_watchdog")
        outcome=classify_trial(frames,[],report,dict(path=[A,B],target_edge=AB),
                               dict(seconds=.6,step_s=.05,minimum_distance_m=1),edges())
        self.assertEqual(outcome["category"],"technical_error")
        self.assertEqual(outcome["fall"]["position"],[2.,0.,-1.5])
        self.assertIsNone(outcome["attribution"]["candidate_edge"])
        self.assertIn("recording_end",[event["kind"] for event in outcome["events"]])

    def test_checks_empty_provenance_repeat_and_contradiction(self):
        profile=dict(lane_ids=[A,B,C],identity={"osm_sha256":"a","xodr_sha256":"b","scene_sha256":"c"})
        i=inventory()
        i["edges"][BC]["geometric_flags"]=["curvature"]
        cp=empty_checkpoint(profile,i)
        require_checkpoint(cp,profile)
        with self.assertRaises(ValueError):
            require_checkpoint(cp,dict(profile,identity={"xodr_sha256":"other"}))
        for a in [attempt("x","technical_error",failure=True),attempt("y","mobility_error",failure=True,ambiguous=True)]:
            learn(cp,a)
        finalize_status(cp)
        self.assertEqual(cp["excluded_edges"],[])
        self.assertEqual(cp["edges"][AB]["observations"],[])
        learn(cp,attempt("D1","mobility_error",failure=True))
        finalize_status(cp)
        self.assertEqual(cp["excluded_edges"],[])
        learn(cp,attempt("R_D1","mobility_error",failure=True))
        finalize_status(cp)
        self.assertEqual(cp["excluded_edges"],[AB])
        self.assertEqual(network_change(i,cp)["exploration"]["cycle_reach"],0)
        learn(cp,attempt("good","success"))
        finalize_status(cp)
        self.assertEqual(cp["excluded_edges"],[])
        self.assertFalse(i["edges"][AB]["observations"])

    def test_repeats_are_budgeted_per_edge_and_success(self):
        inputs=[attempt("D0","technical_error",failure=True),attempt("D1","mobility_error",failure=True),
                attempt("D2","mobility_error",failure=True),attempt("D3","success"),
                attempt("D4","success"),attempt("D5","success")]
        result=repeat_choices(inputs,{"repeat_rules":{"problem_max":2,"success_max":2}})
        self.assertEqual([a["id"] for a in result],["D1","D3","D4"])

    def test_partial_tail_and_relative_comparison(self):
        with tempfile.TemporaryDirectory() as test:
            p=Path(test)/"frames.jsonl"
            p.write_text('{"frame":1}\n{"fr')
            self.assertEqual(read_rows(p),([{"frame":1}],True))
            self.assertEqual(read_rows(p.with_name("missing.jsonl")),([],False))
        a=[row(0,A),row(1,B)]
        b=deepcopy(a)
        for r in b:
            r["frame"]+=50
        self.assertTrue(compare_rows(a,b)["identical"])
        b[1]["position"][0]+=1.
        self.assertAlmostEqual(compare_rows(a,b)["max_xyz_m"],1.)

    def test_long_stops_have_an_explicit_resumption_state(self):
        parked=[row(i,A,speed=0.) for i in range(200)]
        self.assertFalse(stops(parked)[0]["resumed"])
        self.assertTrue(stops(parked+[row(200,A)])[0]["resumed"])
        self.assertEqual(stops(parked[:-1]),[])

    def test_frozen_attempts_reject_changed_seed_start_unknown_case_or_budget(self):
        first = dict(id="D01",seed=8,spawn=[3,-1,10.],path=[A,B])
        second = dict(id="D02",seed=9,spawn=[4,-1,12.],path=[B,C])
        plan = dict(discovery=[first,second],max_runs=3,repeat_rules=dict(problem_max=1,success_max=1))
        check_attempt(plan,first,None,[])
        for variant in (dict(first,seed=10),dict(first,spawn=[3,-1,12.]),dict(first,id="D03"),second):
            with self.assertRaises(ValueError):
                check_attempt(plan,variant,None,[])
        passed = dict(attempt("D01","success"),repeat_of=None,case=first)
        missed = dict(attempt("D02","limited"),repeat_of=None,case=second)
        check_attempt(plan,second,None,[passed])
        with self.assertRaises(ValueError):
            check_attempt(plan,second,"D02",[passed,missed])
        check_attempt(plan,first,"D01",[passed,missed])
        with self.assertRaises(PhaseFailure):
            check_attempt(plan,first,"D01",[passed,missed,dict(passed,repeat_of="D01")])

    def test_prohibited_observed_transition_blocks_strict_success(self):
        frames=[row(i,A if i<5 else B) for i in range(10)]
        result=classify_trial(frames,[],dict(status="completed"),dict(path=[A,B],target_edge=AB),
                              dict(seconds=.5,step_s=.05,minimum_distance_m=3.,allowed_edge_ids=[BC]),edges())
        self.assertEqual(result["category"],"mobility_error")
        self.assertTrue(result["target_observed"])
        self.assertEqual([edge["id"] for edge in result["prohibited_transitions"]],[AB])

    def test_pilot_requires_two_independent_successes_and_a_matching_repeat(self):
        def good(name, x, witness):
            trial = dict(attempt(name,"success"),repeat_of=None,
                         report=dict(start_transform={"position":[x,0.,0.]},
                                     vehicle_geometry={"bounds_extent_m":[2.,1.,.8]}))
            trial["case"].update(witness=witness,nominal_m=550.)
            trial["summary"].update(complete_recording=True,distance_before_fall_m=420.,
                                    events=[],target_observed=True,lanes=[(witness[0],0.)])
            return trial
        first,second = good("D01",10.,[A,B]),good("D02",300.,[B,C])
        plan = dict(discovery=[first["case"],second["case"]],repeat_rules=dict(problem_max=1,success_max=1))
        self.assertEqual(campaign_decision([first,second],plan,True)["two_vehicle_preparation"],"criteria_not_met")
        repeat = dict(deepcopy(first),id="R_D01",repeat_of="D01",repeat_comparison=dict(
            max_xyz_m=0.,max_angle_deg=0.,max_speed_m_s=0.,max_elapsed_delta_s=0.,same_start=True,same_vehicle=True,
            same_seed=True,same_transitions=True,original_finish=None,repeat_finish=None,paired_valid_frames=1200,
            first_frames=1200,second_frames=1200,mismatched_relative_frames=0,mismatched_controls=0,mismatched_lanes=0))
        self.assertEqual(campaign_decision([first,second,repeat],plan,True)["two_vehicle_preparation"],"eligible")
        repeat["repeat_comparison"]["max_xyz_m"]=.002
        self.assertEqual(campaign_decision([first,second,repeat],plan,True)["two_vehicle_preparation"],"criteria_not_met")

    def test_resume_reuses_only_manifested_trials_and_unlaunched_configuration(self):
        with tempfile.TemporaryDirectory() as test:
            root = Path(test)
            mobility = root/"mobility"
            pending = mobility/"D02"
            pending.mkdir(parents=True)
            finished = mobility/"D01"
            finished.mkdir()
            console = finished/"server.log"
            console.write_text("previous log")
            case = dict(id="D01",seed=8)
            plan = dict(discovery=[case,dict(id="D02",seed=9)],max_runs=4)
            configuration = {"validation":{"profile":"bounded_mobility"}}
            write_manifest(mobility/"checkpoint.json",{"attempts":[dict(id="D01",case=case,repeat_of=None)]})
            write_manifest(pending/"configuration.json",{"case":"D02"})
            assets = {str(p.relative_to(root)):file_identity(p,root) for p in mobility.rglob("*") if p.is_file()}
            manifest = root/"run_manifest.json"
            evidence = dict(status="stopped",configuration=configuration,attempted_trials=1,
                started_at="2026-12-16T08:00:00+00:00",finished_at="2026-12-16T08:00:25+00:00",
                phases={"mobility_tests":dict(status="failed",artifacts=assets,
                        error={"detail":"CARLA or Traffic Manager port is in use: 2000"})})
            write_manifest(manifest,evidence)
            continuation = {"validation":{**configuration["validation"],"resume_from":file_identity(manifest)}}
            self.assertEqual(resume_source(root,continuation,plan),(mobility,25.,{}))
            console.write_text("previous log\nfinished shutdown")
            self.assertEqual(resume_source(root,continuation,plan)[2]["mobility/D01/server.log"]["pinned_prefix_bytes"],12)
            console.write_text("replaced log")
            with self.assertRaisesRegex(ValueError,"Previous campaign artifact changed"):
                resume_source(root,continuation,plan)
            console.write_text("previous log")
            (pending/"server.log").touch()
            with self.assertRaisesRegex(ValueError,"unregistered mobility files"):
                resume_source(root,continuation,plan)


if __name__=="__main__":
    unittest.main()
