"""Finite windows, reciprocal weak vertices, and a finite-strength alternative."""
import argparse
import hashlib
import json
import math
from fractions import Fraction as F
from pathlib import Path

import numpy as np


def y_count(y):
    x=math.sqrt(y)
    return 2*(x*math.cosh(x)-math.sinh(x))


def classical_count(y):
    x=math.sqrt(y)
    return 2*(x-1)*math.exp(x)


def vertex(t):
    return 1. if t==0 else t/math.sinh(t)


def pulse(phi, time):
    xx=(1.,2.,3.)
    h=np.diag(np.square(xx)).astype(complex)
    for i,j in ((0,1),(1,2),(2,0)):
        amplitude=math.sqrt(vertex((xx[i]+xx[j])/2)*vertex((xx[i]-xx[j])/2))
        h[i,j]=amplitude*np.exp(1j*phi*(i==2))
        h[j,i]=h[i,j].conjugate()
    ev,vec=np.linalg.eigh(h)
    unitary=(vec*np.exp(-1j*time*ev))@vec.conj().T
    assert np.max(abs(unitary.conj().T@unitary-np.eye(3)))<1e-12
    return abs(unitary.T)**2, 2*(h[0,1]*h[1,2]*h[2,0]).imag


def calculate():
    centers=(1.,4.,9.)
    width=.02
    z=[y_count(y+width)-y_count(y-width) for y in centers]
    leading=[classical_count(y+width)-classical_count(y-width) for y in centers]
    n=[math.floor(1000*y_count(y+width)+.37)-math.floor(1000*y_count(y-width)+.37)
       for y in centers]
    assert all(abs(a-1000*b)<1 for a,b in zip(n,z))
    w=[F(a,sum(n)) for a in n]
    moved=min(n)//2
    p=[[F(0) for _ in n] for _ in n]
    for i, size in enumerate(n):
        p[i][i]=1-F(moved,size)
        p[i][(i+1)%3]=F(moved,size)
    assert [sum(w[i]*p[i][j] for i in range(3)) for j in range(3)]==w
    overlap=min(sum(min(x,y) for x,y in zip(a,b)) for a in p for b in p)
    max_station_error=float(F(1,10000)/overlap)
    ratio_bounds=((float(w[2])-max_station_error)/(float(w[0])+max_station_error),
                  (float(w[2])+max_station_error)/(float(w[0])-max_station_error))
    assert leading[2]/leading[0]<ratio_bounds[0]<n[2]/n[0]<ratio_bounds[1]
    twotime=[]
    for t in (.01,.02,.04):
        pos,third=pulse(math.pi/2,t)
        neg,_=pulse(-math.pi/2,t)
        assert np.max(abs(neg-pos.T))<1e-12
        scaled=(pos[0,1]-pos[1,0])/t**3
        assert abs(scaled/third-1)<.009
        twotime.append({"width_times_E_star":t,
                        "signed_transition_difference":round(float(pos[0,1]-pos[1,0]),11),
                        "difference_over_cubed_time":round(float(scaled),8)})
    return {"round":2570,"centers_E_over_E_star":list(centers),"halfwidth_E_over_E_star":width,
            "disk_integrals_up_to_common_constant":[round(a,10) for a in z],
            "quantile_regulator_window_dimensions":n,"cycled_within_each_bin":moved,
            "finite_strength_rows":[[str(x) for x in row] for row in p],
            "stationary_weights":list(map(str,w)),"dobrushin_gap":str(overlap),
            "allowable_total_leak_and_row_estimation_error":.0001,
            "stationary_TV_error_bound":round(max_station_error,10),
            "bounded_N3_over_N1":[round(v,8) for v in ratio_bounds],
            "classical_area_weight_ratio_finite_windows":round(leading[2]/leading[0],8),
            "JT_disk_weight_ratio_finite_windows":round(z[2]/z[0],8),
            "three_level_real_even_pulses_with_same_weak_vertex":twotime,
            "third_order_coefficient":round(float(third),8)}


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("--check",action="store_true")
    raw=(json.dumps(calculate(),indent=2)+"\n").encode()
    output=Path(__file__).with_name("independent_results.json")
    if a.parse_args().check:
        if raw!=output.read_bytes():
            raise SystemExit("independent results mismatch")
    else:
        output.write_bytes(raw)
    print("2570 independent",hashlib.sha256(raw).hexdigest()[:12])
