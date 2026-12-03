"""Two compact, separated proper-clock readouts on a plane-wave background."""
import argparse
import hashlib
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
SPECTRA = [[(2, 1.)], [(1, 5/8), (3, 3/8)]]
WIDTH = .4
SHIFT_ERROR = .1


def transfer(k):
    x = k * WIDTH / 2
    return (math.sin(x)/x)**2


def direct(k):
    # Independent real-space convolution of the triangular switch.
    steps = 2000
    def imagless(i):
        x = WIDTH*i/steps
        return 2*(1-x/WIDTH)*math.cos(k*x)/WIDTH
    return (WIDTH/steps)*(imagless(0)+imagless(steps)+
               4*sum(imagless(i) for i in range(1,steps,2))+
               2*sum(imagless(i) for i in range(2,steps,2)))/3


def run():
    for k in (1,2,3):
        assert abs(transfer(k)-direct(k))<1e-12
    cov = []
    pressure = []
    for modes in SPECTRA:
        cov.append(sum(w*transfer(k)**2*math.cos(math.pi*k) for k,w in modes))
        # At the same nonconstant compact-envelope jet f=0.7, f'=0.4, f''=-0.1.
        f, fd, fdd = .7,.4,-.1
        wp2 = sum(w*k*k for k,w in modes)
        stress = fd**2+wp2*f*f-(2*fd**2+2*f*fdd)/6
        pressure.append(stress)
        assert sum(w for k,w in modes)==1 and wp2==4
    assert pressure[0]==pressure[1]
    safe = sum(w*transfer(k)**2*math.cos(k*SHIFT_ERROR)
               for spec in SPECTRA for k,w in spec)
    assert safe>1.75 and cov[0]>0 and cov[1]<0
    return {"model_units":"k0=1, variance A=1, compact pulse flat over both readouts",
            "frequency_second_moments":[4,4], "frequency_fourth_moments":[16,31],
            "test_jet_flat_T_UU":[round(x,10) for x in pressure],
            "window_half_width":WIDTH,"separation":round(math.pi,10),
            "calibration_error_bound_on_k0_times_separation":SHIFT_ERROR,
            "vacuum_subtracted_cross_covariances":[round(x,10) for x in cov],
            "nominal_gap":round(cov[0]-cov[1],10),"finite_offset_gap_lower":round(safe,10)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    record=(json.dumps(run(),ensure_ascii=False,indent=2)+"\n").encode()
    filename=HERE/"independent_results.json"
    if parser.parse_args().check:
        if filename.read_bytes()!=record:
            raise SystemExit("saved record differs")
    else:
        filename.write_bytes(record)
    print("2560 independent",hashlib.sha256(record).hexdigest()[:12])
