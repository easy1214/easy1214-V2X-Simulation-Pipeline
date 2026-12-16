"""Frame-bound channel evaluation for named, directed SISO links."""

from ast import literal_eval
from dataclasses import dataclass
import time

from coordinate_transform import xyz_array
from mobility_replay import CHANNEL_ERRORS, complete_link, frame_label, prepare_link


@dataclass(frozen=True)
class SolverResult:
    paths: object
    tx_ids: tuple[str, ...]
    rx_ids: tuple[str, ...]

    def axes(self, expected_tx, expected_rx):
        tx = {key: i for i, key in enumerate(self.tx_ids)}
        rx = {key: i for i, key in enumerate(self.rx_ids)}
        if (len(tx) != len(self.tx_ids) or len(rx) != len(self.rx_ids)
                or tx.keys() != expected_tx or rx.keys() != expected_rx):
            raise ValueError("Solver endpoint inventory differs from the active links")
        shape = self.paths.a[0].shape
        if shape[:4] != (len(rx), 1, len(tx), 1):
            raise ValueError(f"Coefficient tensor incompatible with endpoint inventory: {shape}")
        return tx, rx

    def metadata(self):
        return dict(tx_ids=self.tx_ids, rx_ids=self.rx_ids, a_shape=list(self.paths.a[0].shape),
                    tau_shape=list(self.paths.tau.shape), valid_shape=list(self.paths.valid.shape))


class SceneSolver:
    """Keep one scene. Derive indices from the inventory used by Scene.sources/targets."""

    def __init__(self, scene, rt, sync, orientation):
        self.scene = scene
        self.device_types = {"tx":rt.Transmitter,"rx":rt.Receiver}
        self.solver = rt.PathSolver()
        self.orientation = orientation
        self.sync = sync

    def _update(self, role, current, positions):
        desired = {f"{role}_{key}":point for key,point in positions.items()}
        retained = tuple(name for name in current if name in desired)
        additions = tuple(name for name in desired if name not in current)
        if retained+additions != tuple(desired):
            retained = ()
        keep = set(retained)
        for name in current.keys()-keep:
            self.scene.remove(name)
        for name,position in desired.items():
            if name in keep:
                current[name].position = position
            else:
                self.scene.add(self.device_types[role](name=name,position=position,orientation=self.orientation))

    def __call__(self, tx, rx, settings):
        self._update("tx",self.scene.transmitters,tx)
        self._update("rx",self.scene.receivers,rx)
        # Sionna RT 1.2.2 Scene.sources/targets iterate these same ordered dictionaries.
        tx_order = tuple(name.removeprefix("tx_") for name in self.scene.transmitters)
        rx_order = tuple(name.removeprefix("rx_") for name in self.scene.receivers)
        paths = self.solver(scene=self.scene,**settings)
        self.sync()
        return SolverResult(paths,tx_order,rx_order)


def evaluate_frame(frame, endpoints, links, solve, settings, strategy, *, frequency_hz=None):
    """Emit every configured link. Solver work and duration belong to the common frame."""
    if strategy not in ("batch","separate") or len(set(links)) != len(links):
        raise ValueError("Invalid strategy or duplicate directed link")
    started = time.perf_counter()
    rows = [dict(prepare_link(frame,endpoints,link.tx,link.rx,frequency_hz=frequency_hz),
                 direct_paths=None,indirect_paths=None) for link in links]
    for row in rows:
        if row["status"] is not None:
            row.update(distance_m=None,fspl_db=None)
    valid = [index for index,row in enumerate(rows) if row["status"] is None]
    groups = ([valid] if valid else []) if strategy == "batch" else [[index] for index in valid]
    calls, solver_wall = [], 0.0
    for group in groups:
        tx = {rows[i]["tx_id"]:rows[i]["tx_position_m"] for i in group}
        rx = {rows[i]["rx_id"]:rows[i]["rx_position_m"] for i in group}
        before = time.perf_counter()
        call = {"requested_tx":list(tx),"requested_rx":list(rx)}
        try:
            outcome = solve(tx,rx,settings)
        except CHANNEL_ERRORS as error:
            call.update(error=str(error))
        call["wall_s"] = time.perf_counter()-before
        solver_wall += call["wall_s"]
        calls.append(call)
        if "error" in call:
            for i in group:
                rows[i].update(status="solver_error",error=call["error"])
            continue
        try:
            tx_axis,rx_axis = outcome.axes(tx.keys(),rx.keys())
            call.update(outcome.metadata())
        except CHANNEL_ERRORS as error:
            call.update(error=str(error))
            for i in group:
                rows[i].update(status="solver_error",error=str(error))
            continue
        for i in group:
            row = rows[i]
            try:
                metric,ndirect,nindirect = complete_link(row,outcome.paths,
                    rx_index=rx_axis[row["rx_id"]],tx_index=tx_axis[row["tx_id"]])
                rows[i] = dict(metric,direct_paths=ndirect,indirect_paths=nindirect)
            except CHANNEL_ERRORS as error:
                row.update(status="solver_error",error=str(error))
    telemetry = dict(**frame_label(frame),strategy=strategy,active_links=len(valid),solver_calls=len(calls),
                     solver_wall_s=solver_wall,frame_wall_s=time.perf_counter()-started,calls=calls)
    return rows,telemetry


def row_index(rows):
    indexed = {}
    for row in rows:
        key = (int(row["frame"]),row["link_id"])
        if key in indexed:
            raise ValueError(f"Duplicate frame-link result: {key}")
        indexed[key] = row
    return indexed


def csv_position(value):
    """Read WP6's Python tuple/list or WP7's JSON array without executing text."""
    point = xyz_array(literal_eval(value),name="CSV antenna position")
    if point.shape != (3,):
        raise ValueError("CSV antenna position must be one XYZ point")
    return tuple(map(float,point))
