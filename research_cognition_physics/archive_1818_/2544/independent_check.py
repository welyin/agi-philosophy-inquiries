"""Two-angle timing from a conserved two-vertex elastic/capture trajectory."""
import argparse
import cmath
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def det(x,y):
    return x[0]*y[1]-x[1]*y[0]


def direction(which, tolerance):
    mass, beam, outgoing, receiver = 1., 2., 2/3, 9.
    pi = np.array([0.,0.,beam])
    pf = np.array([outgoing,0.,0.])
    recoil = pi-pf
    energy = beam+mass-outgoing
    assert np.isclose(energy**2-recoil@recoil,mass**2)
    unit = recoil/np.linalg.norm(recoil)
    speed = np.linalg.norm(recoil)/energy
    normal=np.array([0.,1.,0.])
    tilt=.5
    cosine=math.sqrt(1-tilt**2)
    n=normal*cosine+which*tilt*unit
    e1=unit*cosine-which*tilt*normal
    e2=np.cross(n,e1)
    def tt(e,p):
        x,y=p@e1,p@e2
        return np.array([x*x-y*y,2*x*y])/(e-n@p)
    first=tt(outgoing,pf)-tt(beam,pi)+tt(energy,recoil)
    last=tt(energy+receiver,recoil)-tt(energy,recoil)
    assert np.linalg.norm(first+last-(tt(outgoing,pf)-tt(beam,pi)+tt(energy+receiver,recoil)))<1e-12
    delay=1-which*tilt*speed
    ratio=cmath.exp(1j*delay)
    # Different complex gains for the two stations, common to both corrected polarizations there.
    gain=(1.6-.7j) if which==1 else (-.21+.63j)
    news=gain*(first+ratio*last)
    measured=det(first,news)/det(news,last)
    assert abs(ratio-measured)<1e-12
    cross=abs(det(first,last))
    limit=tolerance*(np.linalg.norm(first)+np.linalg.norm(last))/(cross-tolerance*np.linalg.norm(last))
    phase_error=math.asin(limit)
    for j in range(16):
        error=tolerance*np.array([cmath.exp(2j*j),cmath.exp(3.1j*j)])/math.sqrt(2)
        noisy=first+ratio*last+error
        obs=det(first,noisy)/det(noisy,last)
        assert abs(cmath.phase(obs/ratio))<=phase_error+1e-13
    return {"which":which, "first_polarizations":first.tolist(),"capture_polarizations":last.tolist(),
            "oriented_area_of_two_templates":float(det(first,last)),
            "delay_in_flight_time_units":cmath.phase(measured),
            "absolute_phase_error_rad":phase_error}


def calculate():
    tol=.01
    hi,lo=direction(-1,tol),direction(1,tol)
    h,l=hi["delay_in_flight_time_units"],lo["delay_in_flight_time_units"]
    dh,dl=hi["absolute_phase_error_rad"],lo["absolute_phase_error_rad"]
    def speed(h,l):
        return (h-l)/(.5*(h+l))
    v=speed(h,l)
    assert abs(v-2*math.sqrt(10)/7)<1e-12
    raw_heat=math.sqrt((34/3)**2-40/9)-10
    return {"settings":[hi,lo],"frequency_times_actual_flight_time":1,
            "per_station_additive_vector_error_budget_after_normalization":tol,
            "recovered_speed_over_c":v,"worst_case_speed_interval":[speed(h-dh,l+dl),speed(h+dh,l-dl)],
            "independently_readable_receiver_internal_energy_in_target_mass_units":raw_heat}


def tidy(x):
    if isinstance(x,float): return round(x,11) or 0.0
    if isinstance(x,list): return [tidy(v) for v in x]
    if isinstance(x,dict): return {k:tidy(v) for k,v in x.items()}
    return x


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    raw=(json.dumps(tidy(calculate()),indent=2,sort_keys=True)+"\n").encode()
    dest=Path(__file__).with_name("independent_results.json")
    if args.check:
        if dest.read_bytes()!=raw: raise SystemExit("stored results differ")
    else:
        dest.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest()[:12])
