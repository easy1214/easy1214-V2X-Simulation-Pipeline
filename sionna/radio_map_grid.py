"""Numerical contract for a rectangular east/north radio map in the WP4 Y-up frame."""

from dataclasses import dataclass
import csv
import math

import numpy as np

from channel_metrics import C_M_S, FREQUENCY_HZ


def validate_station_binding(station, reference, identities, antenna):
    if (station["identities"]!=identities or reference["stations"]!={"rsu1":station}
            or reference["stage"]!="completed" or reference["identities"]!=identities
            or reference["frequency_hz"]!=FREQUENCY_HZ or reference["antenna"]!=antenna):
        raise ValueError("RSU binding differs from the verified scene or WP7 radio configuration")


@dataclass(frozen=True)
class Grid:
    bounds: tuple  # west, east, south, north in local metres
    cell_m: float
    height_m: float

    def __post_init__(self):
        w,e,s,n = self.bounds
        if not (all(math.isfinite(x) for x in (*self.bounds,self.cell_m,self.height_m)) and
                self.cell_m>0 and w<e and s<n):
            raise ValueError("Invalid grid geometry")
        if any(not math.isclose(x,round(x),abs_tol=1e-8,rel_tol=0) for x in self.ratios):
            raise ValueError("Raster bounds must contain an integer number of complete cells")

    @property
    def ratios(self):
        w,e,s,n = self.bounds
        return (n-s)/self.cell_m,(e-w)/self.cell_m

    @property
    def shape(self):
        return tuple(round(x) for x in self.ratios)

    @property
    def arguments(self):
        w,e,s,n = self.bounds
        return dict(center=((w+e)/2,self.height_m,-(s+n)/2),orientation=(0.,0.,-math.pi/2),
                    size=(e-w,n-s),cell_size=(self.cell_m,self.cell_m))

    def centers(self):
        w,_,s,_ = self.bounds
        rows,cols = np.indices(self.shape)
        return np.stack((w+(cols+.5)*self.cell_m,np.full(self.shape,self.height_m),
                         -s-(rows+.5)*self.cell_m),axis=-1)

    def locate(self,east,north):
        w,e,s,n = self.bounds
        if not (w<=east<e and s<=north<n):
            return None
        return int((north-s)//self.cell_m),int((east-w)//self.cell_m)

    def check_solver_tensors(self,centers,gain):
        if (centers.shape!=(*self.shape,3) or gain.shape!=(1,*self.shape)
                or not np.allclose(centers,self.centers(),atol=2e-4,rtol=0.)):
            raise ValueError("Unexpected planar measurement axes or transmitter inventory")
        return gain[0]


def reference_grid(options, reference, road_offset_m):
    """Translate receiver height into the archived absolute metre convention."""
    expected=Grid(tuple(reference["bounds"]),reference["cell_m"],reference["height_m"])
    grid=Grid(expected.bounds,options["cell_m"],options["receiver_height_m"]+round(road_offset_m,6))
    if options.get("require_wp10_reference") and grid!=expected:
        raise ValueError("The complete reference requires the WP10 raster")
    return grid,expected


def loss_db(gain):
    g = np.asarray(gain,dtype=float)
    return -10*np.log10(g,where=g>0,out=np.full(g.shape,np.nan))


def free_space(points,source,frequency_hz=FREQUENCY_HZ):
    if not math.isfinite(frequency_hz) or frequency_hz<=0:
        raise ValueError("Carrier must be finite and positive")
    distance = np.linalg.norm(np.asarray(points)-source,axis=-1)
    valid = (distance>0) & np.isfinite(distance)
    gain = np.divide(C_M_S/(4*math.pi*frequency_hz),distance,where=valid,out=np.full(distance.shape,np.nan))**2
    return distance,gain,loss_db(gain),valid


def combine(gain,excluded):
    gains = np.asarray(gain,dtype=float)
    mask = np.asarray(excluded,dtype=bool)
    if gains.shape != mask.shape:
        raise ValueError("Mask shape does not match radio map")
    failed = ~np.isfinite(gains) | (gains<0)
    status = np.where(failed,"technical_error",np.where(mask,"excluded",np.where(gains==0,"zero","positive")))
    return status,loss_db(np.where(status=="positive",gains,np.nan))


def aggregate(gain,step_m,common_m):
    size = common_m/step_m
    if size != round(size) or size<1:
        raise ValueError("Common bins must contain full cells")
    k = round(size)
    n,m = gain.shape
    return gain.reshape(n//k,k,m//k,k).mean(axis=(1,3))


def export_csv(path,grid,fields):
    centers = grid.centers()
    if any(v.shape!=grid.shape for v in fields.values()):
        raise ValueError("Mismatched export fields")
    with path.open("x",newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["row","column","east_m","north_m","scene_x_m","scene_y_m","scene_z_m",*fields])
        for i,j in np.ndindex(grid.shape):
            x,y,z = centers[i,j]
            values = [v[i,j].item() for v in fields.values()]
            writer.writerow([i,j,x,-z,x,y,z,*[None if isinstance(v,float) and not math.isfinite(v) else v for v in values]])
