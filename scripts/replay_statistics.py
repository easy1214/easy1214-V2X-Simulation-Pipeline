"""Frame/link contract, numerical regression and common channel statistics."""

from collections import Counter
import csv
import json
import math
from pathlib import Path
from statistics import median, quantiles


IDENTITY = ("world_id","frame","elapsed_s","simulation_time_s","tx_id","rx_id","link_id")
STATES = {"ok","no_paths","invalid_geometry","missing_endpoint","invalid_input",
          "geometry_error","solver_error","zero_gain","calculation_error"}
HARD_ERRORS = {"geometry_error","solver_error","calculation_error","zero_gain"}
TOLERANCES = {
    "time_s": 1e-4, "position_m": 1e-6, "distance_m": 1e-6, "fspl_db": 1e-5,
    "pathloss_db": .02, "delay_ns": .1,
}


def read_csv(path):
    with Path(path).open(newline="",encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def number(value):
    if value in ("",None):
        return None
    result=float(value)
    if not math.isfinite(result):
        raise ValueError(f"Nonfinite delivered metric: {value}")
    return result


def distribution(values):
    values=sorted(v for v in values if v is not None)
    if not values:
        return {"count":0}
    p05,p95=(values[0],values[0]) if len(values)==1 else (
        (q:=quantiles(values,n=20,method="inclusive"))[0],q[-1])
    return dict(count=len(values),minimum=values[0],maximum=values[-1],median=median(values),p05=p05,p95=p95)


def summary(rows, expected_count):
    def stats(subset, count):
        status=Counter(r["status"] for r in subset)
        fspl=[number(r["fspl_db"]) for r in subset]
        rt=[number(r["pathloss_db"]) if r["status"]=="ok" else None for r in subset]
        paired=[b-a for a,b in zip(fspl,rt,strict=True) if a is not None and b is not None]
        valid_fspl=sum(v is not None for v in fspl)
        valid_rt=sum(v is not None for v in rt)
        classified=dict(direct=sum(r["status"]=="ok" and r["connection"]=="direct" for r in subset),
                        indirect_only=sum(r["status"]=="ok" and r["connection"]=="indirect" for r in subset),
                        no_paths=status["no_paths"],invalid_or_missing=sum(status[k] for k in STATES-{"ok","no_paths"}))
        return dict(expected=count,rows=len(subset),missing_rows=count-len(subset),statuses=dict(status),
                    valid_fspl=valid_fspl,valid_sionna=valid_rt,comparable_pairs=len(paired),**classified,
                    fractions_of_expected={k:v/count for k,v in dict(valid_fspl=valid_fspl,
                            valid_sionna=valid_rt,**classified).items()} if count else {},
                    distributions=dict(fspl_db=distribution(fspl),sionna_db=distribution(rt),
                        sionna_minus_fspl_db=distribution(paired),
                        rms_delay_spread_ns=distribution(number(r["rms_delay_spread_ns"])
                                                       for r in subset if r["status"]=="ok"),
                        earliest_delay_ns=distribution(number(r["earliest_delay_ns"])
                                                      for r in subset if r["status"]=="ok"),
                        distance_m=distribution(map(lambda r:number(r["distance_m"]),subset))))
    return stats(rows,expected_count)


def checked_index(rows, frames, links, *, frequency_hz, fspl, tolerance=1e-5):
    grid={int(f["frame"]):f for f in frames}
    expected={f"{a}->{b}":(a,b) for a,b in links}
    index={}
    for row in rows:
        number_id=int(row["frame"])
        key=number_id,row["link_id"]
        frame=grid.get(number_id)
        if (key in index or frame is None or expected.get(row["link_id"])!=(row["tx_id"],row["rx_id"])
                or int(row["world_id"])!=frame["world_id"]
                or any(abs(float(row[k])-frame[k])>TOLERANCES["time_s"] for k in ("elapsed_s","simulation_time_s"))):
            raise ValueError(f"Invalid frame/link identity: {key}")
        state=row["status"]
        if state not in STATES:
            raise ValueError(f"Unsupported status {state!r}")
        if state in {"ok","no_paths"}:
            if row["geometry_tx"]!="ok" or row["geometry_rx"]!="ok":
                raise ValueError(f"Analysis used invalid geometry at {key}")
            distance=math.dist(json.loads(row["tx_position_m"]),json.loads(row["rx_position_m"]))
            if (not math.isclose(distance,number(row["distance_m"]),abs_tol=1e-6,rel_tol=0.)
                    or not math.isclose(fspl(distance,frequency_hz),number(row["fspl_db"]),
                                        abs_tol=tolerance,rel_tol=0.)):
                raise ValueError(f"Invalid distance or FSPL at {key}")
        elif state in {"invalid_geometry","missing_endpoint","invalid_input","geometry_error"} and row["fspl_db"]:
            raise ValueError(f"Numeric FSPL on invalid geometry at {key}")
        if state=="ok":
            loss=number(row["pathloss_db"])
            gain=number(row["total_gain"])
            if (loss is None or gain is None or gain<=0 or int(row["num_paths"])<=0
                    or row["connection"] not in {"direct","indirect"}
                    or not math.isclose(loss,-10*math.log10(gain),abs_tol=tolerance,rel_tol=0.)
                    or any(number(row[k]) is None or number(row[k])<0 for k in
                           ("earliest_delay_ns","mean_delay_ns","rms_delay_spread_ns"))):
                raise ValueError(f"Invalid Sionna metrics at {key}")
        elif row["pathloss_db"] or (state=="no_paths" and int(row["num_paths"])!=0):
            raise ValueError(f"Numeric Sionna loss without a valid channel at {key}")
        index[key]=row
    if len(index)!=len(grid)*len(expected):
        raise ValueError("Incomplete frame/link product")
    return index


def compare_channels(current, reference, tolerances):
    def index(rows):
        result={(int(row["frame"]),row["link_id"]):row for row in rows}
        if len(result)!=len(rows):
            raise ValueError("Duplicate comparison row")
        return result

    left,right=map(index,(current,reference))
    maxima={}
    errors=[]
    for key in sorted(left.keys()|right.keys()):
        if key not in left or key not in right:
            errors.append(dict(key=key,field="inventory"))
            continue
        a,b=left[key],right[key]
        fields=("world_id","tx_id","rx_id","status","geometry_tx","geometry_rx","num_paths","connection","direct_path")
        fields+=tuple(k for k in ("direct_paths","indirect_paths") if k in b)
        for k in fields:
            if a[k]!=b[k]:
                errors.append(dict(key=key,field=k,current=a[k],reference=b[k]))
        for field in ("tx_position_m","rx_position_m","distance_m","fspl_db","pathloss_db",
                      "earliest_delay_ns","mean_delay_ns","rms_delay_spread_ns","elapsed_s","simulation_time_s"):
            x,y=a[field],b[field]
            if not x or not y:
                if x!=y:
                    errors.append(dict(key=key,field=field,current=x,reference=y))
                continue
            if field.endswith("position_m"):
                error=math.dist(json.loads(x),json.loads(y))
                limit=tolerances["position_m"]
            else:
                error=abs(number(x)-number(y))
                bound="delay_ns" if field.endswith("_ns") else "time_s" if field in IDENTITY else field
                limit=tolerances[bound]
            maxima[field]=max(maxima.get(field,0.),error)
            if error>limit:
                errors.append(dict(key=key,field=field,error=error,tolerance=limit,current=x,reference=y))
    return dict(passed=not errors,compared=len(left.keys()&right.keys()),max_absolute_difference=maxima,
                differences=errors,tolerances=tolerances)


def compare_visual(current, reference, db_tolerance):
    def index(rows):
        result={(int(r["frame"]),r["link_id"],r["model"]):r for r in rows}
        if len(result)!=len(rows):
            raise ValueError("Duplicate display state")
        return result
    left,right=map(index,(current,reference))
    errors=[]
    max_db=0.
    for key in sorted(left.keys()|right.keys()):
        if key not in left or key not in right:
            errors.append(dict(key=key,fields=["inventory"]))
            continue
        a,b=left[key],right[key]
        fields=[k for k in ("timing","status","color_class","color_hex","source_channel_frame",
                            "geometry_status","expected_channel_frame","age_frames","source_status",
                            "source_connection","actor_id","rsu_id","receiver_id","receiver_actor_id")
                if a.get(k)!=b.get(k)]
        x,y=number(a["pathloss_db"]),number(b["pathloss_db"])
        if x is None or y is None:
            if x!=y:
                fields.append("pathloss_db")
        else:
            max_db=max(max_db,abs(x-y))
            if abs(x-y)>db_tolerance:
                fields.append("pathloss_db")
        if fields:
            errors.append(dict(key=key,fields=fields))
    return dict(passed=not errors,compared=len(left.keys()&right.keys()),max_pathloss_difference_db=max_db,
                differences=errors)


def compare_relative_channels(current, reference, tolerances):
    """Compare solver output only where the directed links have the same antenna poses."""
    def relative(rows):
        first=min(int(r["frame"]) for r in rows)
        t0=float(min(rows,key=lambda r:int(r["frame"]))["simulation_time_s"])
        mapping={}
        for row in rows:
            frame=int(row["frame"])-first
            key=frame,row["link_id"]
            if key in mapping:
                raise ValueError(f"Duplicate relative link: {key}")
            mapping[key]=dict(row,frame=frame,world_id="relative",
                              simulation_time_s=float(row["simulation_time_s"])-t0)
        return mapping

    left,right=map(relative,(current,reference))
    comparable_current,comparable_reference=[],[]
    changed=[]
    for key in sorted(left.keys()&right.keys()):
        pair=left[key],right[key]
        def distance(field):
            x,y=[r.get(field) for r in pair]
            return (math.dist(json.loads(x),json.loads(y)) if x and y else
                    0. if not x and not y else math.inf)
        if all(distance(k)<=tolerances["position_m"] for k in ("tx_position_m","rx_position_m")):
            comparable_current.append(pair[0])
            comparable_reference.append(pair[1])
        else:
            changed.append(key)
    exact=compare_channels(comparable_current,comparable_reference,tolerances)
    missing=sorted(left.keys()^right.keys())
    return dict(passed=exact["passed"] and not missing,comparison=exact,comparable=len(comparable_current),
                changed_antenna_positions=changed,unpaired_relative_keys=missing)
