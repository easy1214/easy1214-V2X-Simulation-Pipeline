# V2X Simulation Pipeline

This pipeline uses CARLA to generate or replay vehicle trajectories and Sionna RT to model radio propagation in an OpenStreetMap-derived scene. It compares free-space path loss (FSPL) with ray-traced path loss for vehicle-to-vehicle (V2V) and vehicle-to-infrastructure (V2I) links at the same antenna positions and sampling times. Outputs include channel tables, trajectory visualizations, synchronized videos, and radio maps.

## Architecture

| Component | Responsibility |
| --- | --- |
| `pipeline/run.py` | Selects the execution mode, verifies inputs, coordinates the run, and records phase status and artifact checksums. |
| `scripts/` and `blender/` | Convert OSM extracts to OpenDRIVE and a ray-tracing scene, check map topology, and validate CARLA mobility and recorded poses. |
| `sionna/` | Transforms antenna coordinates, computes channel metrics, and produces visualizations, video overlays, and radio maps. |
| `configs/`, `maps/`, and `reference/` | Provide scenario settings, OSM inputs, and checksum-bound reference artifacts. |

## Requirements and setup

Run commands from the repository root. The reference environment is Linux with Python 3.10, SUMO/netconvert 1.25.0 and PROJ (`cct`) on `PATH`, and an NVIDIA GPU with CUDA support and `nvidia-smi` for ray tracing.

- Place CARLA 0.9.15 under `carla/` so that `carla/CarlaUE4.sh` is available. Install the matching CARLA Python API, NumPy, Matplotlib, and Pillow in the environment used to launch the pipeline.
- Place Blender 4.2.22 at `tools/blender_versions/blender-4.2.22-linux-x64/blender`. Enable Blosm 2.7.27 and Mitsuba-Blender 0.1alpha for scene export. Video encoding requires a Blender build with FFmpeg and H.264 support.
- Create `sionna/.venv` for the channel and scene worker. The reference package versions are Sionna RT 1.2.2, Mitsuba 3.8.0, Dr.Jit 1.3.1, NumPy 2.2.6, Matplotlib 3.10.9, and Pillow 12.2.0.

## Configuration and execution

Scenario JSON files select an execution mode, map and recording inputs, vehicle and antenna settings, directed links, sampling rates, solver parameters, and optional outputs. To validate a new OSM extract, copy `configs/scenarios/new_map_validate_static.template.json` and set `map.osm_input`. Each pipeline run writes its own output directory under `results/` by default.

| Mode | Operation |
| --- | --- |
| `validate` | Prepare and check a map. The static profile checks conversion, loading, topology, and geometry. |
| `replay` | Compute channels from a validated recording without starting CARLA for the mobility phase. |
| `simulate` | Record a new synchronized CARLA drive, validate the resulting poses, and compute channels. The E1 full profile also requests RGB replay and video export. |

## Quick Start

Run the E1 reference scenario to record a synchronized CARLA drive, validate the resulting poses, and compute FSPL and ray-traced V2I channels. This profile also generates visualizations and requests RGB replay and video export. Integrated radio-map output is disabled in the supplied profile.

```bash
python pipeline/run.py configs/scenarios/june_e1_full.json
```

## Optional Commands

Run these commands independently and in any order. None is a prerequisite for the full simulation in Quick Start.

### Show command-line options

List the available options, including how to select an output directory or run a preflight check.

```bash
python pipeline/run.py --help
```

### Check reference inputs

Verify the E1 replay configuration and checksum-bound inputs without starting CARLA or computing radio channels. This helps reproduce a run by detecting missing or modified artifacts before computation.

```bash
python pipeline/run.py configs/scenarios/june_e1_replay.json --preflight-only
```

### Validate a map

Run the static Marli profile to check OSM conversion, scene and CARLA map loading, topology, and geometry without driving vehicles. This mode isolates map preparation and geometry checks from mobility and radio analysis.

```bash
python pipeline/run.py configs/scenarios/luebeck_marli_validate_static.json
```

### Analyze radio channels from a recording

Recompute FSPL and Sionna RT for the validated E1 recording without starting a new CARLA drive. Reusing the same poses lets you examine channel results independently of mobility generation.

```bash
python pipeline/run.py configs/scenarios/june_e1_replay.json
```

### Run automated tests

Check the pipeline's software behavior without launching a full simulation. The tests cover input validation, channel metrics, and output handling to help catch regressions.

```bash
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s tests -v
```

### Generate a radio map separately

Generate the June coverage grid from the included F1 inputs. The standalone command supports spatial coverage analysis independently of a new CARLA drive. It can also produce the checksum-bound comparison grid used by the optional integrated E1 output.

```bash
PYTHONPATH=scripts:sionna sionna/.venv/bin/python - <<'PYMAP'
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from map_manifest import file_identity
from run_radio_map import execute

config = json.loads(Path("configs/radio_map_june.json").read_text())
archive = json.loads(Path(config["sources"]["archive"]["path"]).read_text())
for ref in archive["artifacts"].values():
    ref["path"] = str(Path(ref["path"]).resolve())
with TemporaryDirectory() as work:
    path = Path(work) / "f1-inputs.json"
    path.write_text(json.dumps(archive))
    config["sources"]["archive"] = file_identity(path)
    execute(config, Path("results/radio-map-june"))
PYMAP
```

To enable the integrated E1 output, set `outputs.radio_map.enabled` to `true` in a copy of the E1 scenario. Add the generated `run.json` and `radio_map.npz` as `replay.radio_map_inputs.reference_run` and `replay.radio_map_inputs.reference_grid`, respectively. Each reference requires `path` and `sha256`.

## Validated scope

The included reference scenarios are June A1 (V2V) and F1 and E1 (V2I) at 5.9 GHz, using a static Sionna scene and virtual antennas. Static map processing has been validated for Eimsbüttel and Marli. New maps, recordings, and radio profiles require their own checks.

## Licensing and attribution

Map extracts and derived map data contain information from © OpenStreetMap contributors, made available under the Open Database License (ODbL) 1.0. Include visible OpenStreetMap attribution when distributing generated maps, figures, or videos. [OpenStreetMap copyright and attribution](https://www.openstreetmap.org/copyright) · [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/)

External programs and add-ons remain subject to their respective licenses. This repository does not grant a new license for the project code.
