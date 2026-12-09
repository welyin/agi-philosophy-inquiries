"""Matched rectangular guide. Energy current and force per switched photon."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
C = CFG["vacuum_c_m_s"]
H = CFG["planck_J_s"]
KB = CFG["boltzmann_J_K"]
CAL = CFG["calibration"]
LENGTH = CFG["bulk_force_plate_length_m"]


def cuts(a, b, m, n):
    cx, cy = C*m/(2*a), C*n/(2*b)
    return cx, math.hypot(cx, cy)


def modes(a, b, lo, hi):
    # For every fixture below, m,n>3 cannot propagate at these frequencies.
    assert 4*C/(2*max(a,b)) > hi
    modes_here = []
    for m in range(4):
        for n in range(4):
            if m+n == 0:
                continue
            _, fc = cuts(a,b,m,n)
            assert not lo <= fc <= hi, "a passband intersects a cutoff"
            if fc < lo:
                modes_here.append(("TE",m,n))
                if m*n:
                    modes_here.append(("TM",m,n))
    return modes_here


def heat_spectrum(f, hot, cold):
    return H*f*(1/np.expm1(H*f/(KB*hot)) - 1/np.expm1(H*f/(KB*cold)))


def force_per_watt(f, a, b, m, n, length):
    cx, fc = cuts(a,b,m,n)
    return length*cx**2 / (C*a*f*np.sqrt((f-fc)*(f+fc)))


def integrate(a,b,lo,hi,hot,cold,length):
    accepted = modes(a,b,lo,hi)
    f = np.linspace(lo,hi,2049)
    flux = heat_spectrum(f,hot,cold)
    power = np.zeros(f.size)
    force = np.zeros(f.size)
    for _,m,n in accepted:
        power += flux
        force += flux*force_per_watt(f,a,b,m,n,length)
    dx = (hi-lo)/(f.size-1)
    def bounds(sample):
        assert np.all(np.diff(sample)<=0)
        # Positive decreasing integrands give deterministic Darboux enclosures.
        return [float(dx*np.sum(sample[1:]))*(1-1e-13),
                float(dx*np.sum(sample[:-1]))*(1+1e-13)]
    return [f"{kind}{m}{n}" for kind,m,n in accepted], np.array([bounds(power),bounds(force)])


def measure(label,hot):
    a,b = np.array(CFG["fixtures_mm"][label])/1000
    cold = CFG["cold_K"]
    geom = CAL["half_dimension_mm"]/1000
    dT = CAL["temperature_half_K"]
    df = CAL["frequency_edge_half_GHz"]*1e9
    dL = CAL["plate_length_half_m"]
    readings = []
    lower = np.zeros(2)
    upper = np.zeros(2)
    central = np.zeros(2)
    for window in CFG["ports_GHz"]:
        lo,hi=np.array(window)*1e9
        names, numbers=integrate(a,b,lo,hi,hot,cold,LENGTH)
        nominal=numbers.mean(axis=1)
        central+=nominal
        readings.append({"GHz":window,"open":names,"heat_W":nominal[0],"force_N":nominal[1]})
        # Every active branch here is axial m0 or 0n; no mixed-mode force monotonicity assumed.
        for direction in [-1,1]:
            # lower: lower hot, higher cold, narrowed passband, wider wall, shorter measured plate
            modes2,envelope = integrate(a-direction*geom,b-direction*geom,lo-direction*df,hi+direction*df,
                                        hot+direction*dT,cold-direction*dT,LENGTH+direction*dL)
            assert modes2==names
            if direction<0:
                lower+=envelope[:,0]
            else:
                upper+=envelope[:,1]
        for aa,bb in [(a-geom,b+geom),(a+geom,b-geom)]:
            assert modes(aa,bb,lo-df,hi+df)==modes(a,b,lo,hi)
    e=CAL["per_propagating_mode_fraction"]
    bias=np.array([CAL["net_heat_residual_W"],CAL["thermal_plate_residual_N"]])
    return {"passbands":readings,"total_heat_W":central[0],"force_x_N":central[1],
            "heat_interval_W":[(lower*(1-e)-bias)[0],(upper*(1+e)+bias)[0]],
            "force_interval_N":[(lower*(1-e)-bias)[1],(upper*(1+e)+bias)[1]]}


def compute():
    cells={str(t):{tag:measure(tag,t) for tag in CFG["fixtures_mm"]} for t in CFG["hot_K"]}
    for temps in cells.values():
        a,b,c=[temps[tag] for tag in "ABC"]
        assert b["heat_interval_W"][0] > a["heat_interval_W"][1]
        assert b["heat_interval_W"]==c["heat_interval_W"]
        assert b["force_interval_N"][0]>c["force_interval_N"][1]
    a,b=np.array(CFG["fixtures_mm"]["B"])/1000
    _,fc=cuts(a,b,2,0)
    probe={}
    for fg in CFG["threshold_probe_GHz"]:
        f=fg*1e9
        k=2*math.pi/C*math.sqrt(abs(f-fc)*(f+fc))
        span=CFG["pickup_spacing_m"]
        probe[str(fg)]={"imaginary":f<fc,"wave_number_abs_per_m":k,
                        "forward_amplitude_ratio":math.exp(-k*span) if f<fc else 1.,
                        "unwrapped_forward_phase_rad":0. if f<fc else k*span}
    tones={}
    df=1e9*CAL["frequency_edge_half_GHz"]
    da=CAL["half_dimension_mm"]/1000
    e=CAL["per_propagating_mode_fraction"]
    dw=CAL["tone_power_fraction"]
    P=CFG["tone_power_W"]
    f=CFG["tone_GHz"]*1e9
    dL=CAL["plate_length_half_m"]
    for m in [1,2]:
        nominal=P*force_per_watt(f,a,b,m,0,LENGTH)
        low=P*(1-e)*(1-dw)*force_per_watt(f+df,a+da,b,m,0,LENGTH-dL)
        high=P*(1+e)*(1+dw)*force_per_watt(f-df,a-da,b,m,0,LENGTH+dL)
        tones[str(m)]={"x_force_N":nominal,"x_force_interval_N":[low-CAL["tone_plate_residual_N"],
                                                                  high+CAL["tone_plate_residual_N"]]}
    assert tones["2"]["x_force_interval_N"][0]>tones["1"]["x_force_interval_N"][1]
    return {"B_TE20_cutoff_GHz":fc/1e9,"B_TE20_bulk_two_probe":probe,"thermal":cells,
            "tone_equal_watt":tones,"tone_mechanical_ratio":tones["2"]["x_force_N"]/tones["1"]["x_force_N"]}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a:
            compare(a[key],b[key])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    elif isinstance(a,(float,int)) and not isinstance(a,bool):
        assert math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-36)
    else:
        assert a==b


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write",action="store_true")
    group.add_argument("--check",action="store_true")
    args=parser.parse_args()
    r=compute()
    path=HERE/"results.json"
    if args.write:
        path.write_text(json.dumps(r,indent=2)+"\n",encoding="utf-8")
    else:
        compare(json.loads(path.read_text(encoding="utf-8")),r)
        print("2961 two apertures, rotated force and equal-power modal test verified")
