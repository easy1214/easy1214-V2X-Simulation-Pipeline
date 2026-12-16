"""Run one owned CARLA server and guard an iterative validation batch on Linux."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import socket
import subprocess
import sys
import time

from map_manifest import write_manifest


PORTS = (2000, 2001, 2002, 8017)
STALL_PROBE = """
import carla
client = carla.Client('127.0.0.1', 2000, 1)
client.set_timeout(1.0)
print('server_version', client.get_server_version(), flush=True)
world = client.get_world()
settings = world.get_settings()
print('synchronous', settings.synchronous_mode, 'delta', settings.fixed_delta_seconds, flush=True)
snapshot = world.get_snapshot()
print('initial_snapshot_frame', snapshot.frame, flush=True)
try:
    snapshot = world.wait_for_tick(0.8)
    print('observed_frame', snapshot.frame, 'simulation_seconds', snapshot.timestamp.elapsed_seconds, flush=True)
except RuntimeError as error:
    print('read_only_wait', error, flush=True)
"""


def memory_sample(groups):
    available = next(int(line.split()[1]) for line in Path("/proc/meminfo").read_text().splitlines()
                     if line.startswith("MemAvailable:"))
    rss = dict.fromkeys(groups, 0)
    for line in subprocess.check_output(["ps", "-eo", "pgid=,rss="], text=True).splitlines():
        group, size = map(int, line.split())
        if group in rss:
            rss[group] += size
    return available, *rss.values()


def gpu_usage():
    if not shutil.which("nvidia-smi"):
        return None
    try:
        info = subprocess.run(["nvidia-smi","--query-gpu=memory.used","--format=csv,noheader,nounits"],
                              capture_output=True,text=True,timeout=2.)
        return list(map(int,info.stdout.split())) if info.returncode==0 else None
    except (OSError,ValueError,subprocess.TimeoutExpired):
        return None


def stop_owned(process):
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=4)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait(timeout=4)


def progress_token(folder):
    marker = folder / "active_trial.json"
    try:
        active = json.loads(marker.read_text())
    except FileNotFoundError:
        return None, None
    frames = folder / active["name"] / "frames.jsonl"
    try:
        return active, frames.stat().st_size
    except FileNotFoundError:
        return active, None


def stall_reason(active, size, seconds_since_progress, frame_timeout, setup_timeout):
    if active and size and seconds_since_progress >= frame_timeout:
        return "frame_progress_timeout"
    if active and not size and seconds_since_progress >= setup_timeout:
        return "trial_setup_timeout"
    return None


def partial_progress(folder, active):
    if not active:
        return None
    path = folder / active["name"] / "frames.jsonl"
    frames, last = 0, None
    if path.exists():
        with path.open() as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    break
                frames += 1
                last = row["elapsed_s"]
    return {**active, "frames_logged": frames, "last_simulation_elapsed_s": last}


def supervise(args):
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    procs = subprocess.check_output(["ps", "-eo", "stat=,comm="], text=True)
    if any(comm.startswith("CarlaUE4") and not state.startswith("Z")
           for state, comm in (line.split(None, 1) for line in procs.splitlines() if line.strip())):
        raise RuntimeError("An existing CARLA process is active")
    for port in PORTS:
        with socket.socket() as sock:
            sock.settimeout(1)
            if sock.connect_ex(("127.0.0.1", port)) == 0:
                raise RuntimeError(f"Local port {port} is already in use")

    limits=getattr(args,"run_limits",{})
    ready=limits.get("startup_timeout_s",180)
    setup=limits.get("startup_timeout_s",70)
    ram_min=limits.get("minimum_available_ram_gib",8)
    rss_max=limits.get("max_owned_rss_gib",10)
    command = [sys.executable, str(Path(__file__).with_name("run_experimental_map_validation.py").resolve()),
               str(args.xodr.resolve()), "--results", str(args.results.resolve()),
               "--budget", "0", "--seconds", "10", "--navigation-seconds", "60",
               "--fresh-navigation-world", "--auto-spawn", "--reset-navigation-tm",
               "--iterative-trials", str(args.trials), "--replays-per-site", "1",
               "--spawn-capacity", "500", "--min-drive-distance", "300", "--auto-spawn-speed", "30",
               "--ready-timeout", str(ready), "--random-seeds", *map(str, args.seeds)]
    if args.frozen_checkpoint:
        command += ["--frozen-checkpoint"]
    if args.diagnose_frame_stall:
        command += ["--diagnose-frame-stall"]
    if args.skip_intent_probe:
        command += ["--skip-intent-probe"]
    if args.reuse:
        command += ["--reuse", str(args.reuse.resolve())]
    if args.pilot_plan:
        command = [sys.executable, str(Path(__file__).with_name("experimental_two_vehicle.py").resolve()),
                   str(args.xodr.resolve()), "--checkpoint", str(args.reuse.resolve()),
                   "--plan", str(args.pilot_plan.resolve()), "--case", args.pilot_case,
                   "--results", str(args.results.resolve())]
        if getattr(args,"strict_readback",False):
            command += ["--strict-readback","--ready-timeout",str(ready)]
    server_command = ["./CarlaUE4.sh", "-nullrhi", "-nosound"]
    record = {"server_command": server_command, "runner_command": command,
              "budget_wall_s": args.wall_seconds, "frame_timeout_wall_s": args.frame_timeout,
              "setup_timeout_wall_s": setup, "ram_min_available_gib": ram_min, "rss_max_combined_gib": rss_max}
    write_manifest(args.results / "supervisor.json", record)
    begun = time.monotonic()
    folder = active = None
    last_token = (None, None)
    last_progress = begun
    sampled_stall = False
    on_progress = getattr(args,"on_progress",None)
    reason = "runner_exited"
    returncode = 1
    peaks = [0, 0, 0]
    min_available = None
    with ((args.results / "server.log").open("w") as server_log,
          (args.results / "runner.log").open("w") as runner_log,
          (args.results / "memory.tsv").open("w", buffering=1) as memory,
          (args.results / "resources.jsonl").open("x", buffering=1) as trace):
        server = subprocess.Popen(server_command, cwd=args.carla_dir, stdout=server_log,
                                  stderr=server_log, start_new_session=True)
        try:
            runner = subprocess.Popen(command, stdout=runner_log, stderr=runner_log,
                                      start_new_session=True)
            try:
                while runner.poll() is None:
                    now = time.monotonic()
                    available, server_rss, runner_rss = memory_sample((server.pid, runner.pid))
                    min_available = available if min_available is None else min(min_available, available)
                    peaks = [max(old, value) for old, value in zip(peaks, (
                        server_rss, runner_rss, server_rss + runner_rss))]
                    memory.write(f"{now-begun:.2f}\t{available}\t{server_rss}\t{runner_rss}\n")
                    disk=shutil.disk_usage(args.results).free
                    trace.write(json.dumps(dict(seconds=now-begun,host_available_kib=available,
                                 server_rss_kib=server_rss,client_rss_kib=runner_rss,
                                 disk_free_bytes=disk,gpu_total_mib=gpu_usage()))+"\n")
                    if available < ram_min * 1024**2 or server_rss + runner_rss > rss_max * 1024**2:
                        reason = "memory_limit"
                        break
                    if disk < 1024**3:
                        reason = "disk_limit"
                        break
                    if now - begun >= args.wall_seconds:
                        reason = "wall_budget_exhausted"
                        break
                    if server.poll() is not None:
                        reason = "server_exit"
                        break
                    if folder is None:
                        folder = next(args.results.glob("wp26_validation_*"), None)
                    if folder:
                        token = progress_token(folder)
                        active, size = token
                        if on_progress and active:
                            diagnostic=folder/active["name"]/"diagnosis.json"
                            if diagnostic.is_file():
                                on_progress(json.loads(diagnostic.read_text()))
                        if token != last_token:
                            last_progress, last_token = now, token
                        if (args.diagnose_frame_stall and active and size and not sampled_stall
                                and now-last_progress >= 3):
                            sampled_stall = True
                            runner.send_signal(signal.SIGUSR1)
                            with (args.results / "stall_processes.log").open("w") as processes:
                                rows = subprocess.check_output(
                                    ["ps", "-eo", "pgid,pid,ppid,stat,pcpu,rss,wchan:24,comm"],
                                    text=True, timeout=2).splitlines()
                                print(rows[0], file=processes)
                                for line in rows[1:]:
                                    if int(line.split()[0]) in (server.pid, runner.pid):
                                        print(line, file=processes)
                            with (args.results / "stall_probe.log").open("w") as probe_log:
                                try:
                                    subprocess.run([sys.executable, "-c", STALL_PROBE],
                                                   stdout=probe_log, stderr=probe_log, timeout=4)
                                except subprocess.TimeoutExpired:
                                    print("Read-only probe exceeded 4 real seconds", file=probe_log)
                        stalled = stall_reason(active, size, now-last_progress, args.frame_timeout, setup)
                        if stalled:
                            reason = stalled
                            break
                    time.sleep(1)
                if runner.returncode is not None:
                    returncode = runner.returncode
            except KeyboardInterrupt:
                reason = "operator_interrupt"
            finally:
                stop_owned(runner)
        finally:
            stop_owned(server)
    record.update(stop=reason, exit_code=returncode, elapsed_wall_s=time.monotonic()-begun,
                  min_available_kib=min_available, peak_server_rss_kib=peaks[0],
                  peak_runner_rss_kib=peaks[1], peak_combined_rss_kib=peaks[2],
                  partial_attempt=partial_progress(folder, active) if folder and reason != "runner_exited" else None)
    if reason != "runner_exited" and folder and (folder / "validation.json").exists():
        checkpoint = folder / "validation.json"
        validation = json.loads(checkpoint.read_text())
        validation["iteration_stop"] = reason
        validation["technical_interruption"] = record["partial_attempt"]
        write_manifest(checkpoint, validation)
    write_manifest(args.results / "supervisor.json", record)
    print(f"{reason}: {args.results}", flush=True)
    return returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xodr", type=Path)
    parser.add_argument("--results", required=True, type=Path, help="New directory for an isolated batch")
    parser.add_argument("--carla-dir", type=Path, default=Path("carla"))
    parser.add_argument("--reuse", type=Path)
    parser.add_argument("--trials", type=int, default=8)
    parser.add_argument("--wall-seconds", type=float, default=210)
    parser.add_argument("--frame-timeout", type=float, default=12)
    parser.add_argument("--frozen-checkpoint", action="store_true")
    parser.add_argument("--diagnose-frame-stall", action="store_true")
    parser.add_argument("--skip-intent-probe", action="store_true")
    parser.add_argument("--pilot-plan", type=Path)
    parser.add_argument("--pilot-case")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 17, 61, 73, 11, 25, 99, 123])
    args = parser.parse_args()
    if (args.pilot_plan or args.pilot_case) and not (
            args.pilot_plan and args.pilot_case and args.reuse and not args.diagnose_frame_stall):
        parser.error("A pilot requires a plan, case and frozen checkpoint, without stall diagnosis")
    if not (1 <= args.trials <= 16 and 1 <= args.wall_seconds <= 600
            and 1 <= args.frame_timeout <= 60 and len(args.seeds) <= 24):
        parser.error("Batch limits are out of range")
    args.results.mkdir(parents=True, exist_ok=False)
    def interrupt(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    with Path("/tmp/carla_iterative_validation.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return supervise(args)
        except (OSError, RuntimeError) as error:
            print(f"Supervisor stopped: {error}", file=sys.stderr)
            return 1


if __name__ == "__main__":
    sys.exit(main())
