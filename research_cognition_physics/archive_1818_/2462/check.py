"""Compare a finite-aperture area law with direct contour transport in every sharing branch."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def quantum_outputs(phase):
    d = np.exp(1j*math.pi*phase)
    u = np.array([[1,1,1,1],[1,d,-1,-d],[1,-1,1,-1],[1,-d,-1,d]])/2
    law = {}
    for i,j in itertools.combinations_with_replacement(range(4),2):
        counts = tuple(int(i==a)+int(j==a) for a in range(4))
        law[counts] = abs(u[i,0]*u[j,1]+u[j,0]*u[i,1])**2/(1+(i==j))
    assert abs(sum(law.values())-1)<1e-12
    return law


def main_result(p):
    s = json.loads((HERE/p["source"]).read_bytes())
    tagged = json.loads((HERE/p["input_tag"]).read_bytes())
    w = s["weight_per_calibrated_energy"]*p["lever_ratio"]
    d, r, core = s["core_offset"],p["aperture_radius"],s["core_radius"]
    assert r>d+core
    z = r*np.exp(2j*np.pi*np.arange(p["rim_samples"])/p["rim_samples"])
    frequencies = np.fft.fftfreq(len(z))*len(z)
    # Bound on the full unit disk for the regular deflection derivative.
    c1,c3,c5 = .006j,-.002+.001j,.001
    bfree = abs(c1)+3*abs(c3)+5*abs(c5)
    regular = c1*z+c3*z**3+c5*z**5
    screen_power = abs(c1)**2+3*abs(c3)**2*r**4+5*abs(c5)**2*r**8
    slope_bound = 3*w/core**2+bfree
    assert slope_bound<1 and bfree<=s["free_shear_bound"]*p["lever_ratio"]
    t=(d/r)**2
    even,odd=(1+t*t)/(1-t*t)**2,2*t/(1-t*t)**2

    def area(nleft,nright):
        total = w*(nleft+nright)
        diff = w*(nleft-nright)
        return 1-2*total/r**2+(total**2*even+diff**2*odd)/r**4-screen_power

    def rim_area(nleft,nright):
        g = nleft*w/(z-d)+nright*w/(z+d)+regular
        path = z-np.conj(g)
        velocity = np.fft.ifft(1j*frequencies*np.fft.fft(path))
        return float(np.mean((np.conj(path)*velocity).imag)/r**2)

    for i in range(4):
        for j in range(4-i):
            assert abs(area(i,j)-rim_area(i,j)) < 2e-13
    rows, singles = [], []
    for phase in p["phases_in_pi"]:
        law = quantum_outputs(phase)
        marg = [[sum(prob for c,prob in law.items() if c[k]==i) for i in range(3)] for k in range(2)]
        singles.append(marg)
        means = sum(prob*rim_area(c[0],c[1]) for c,prob in law.items())
        rows.append({"phase_over_pi":phase,"mean_area_fraction":round(means,15),
                     "product_of_receipts_mean":round(sum(prob*c[0]*c[1] for c,prob in law.items()),12)})
    assert np.allclose(singles[0],singles[1])
    gap = w*w/(2*(r*r+d*d)**2)
    assert abs(rows[0]["mean_area_fraction"]-rows[1]["mean_area_fraction"]-gap)<2e-14
    tag_prob=math.prod(x/(1+x)**2 for x in tagged["mean_input"])
    placement_gap=area(3,0)-area(2,1)
    assert abs(placement_gap-8*w**2*odd/r**4)<1e-13
    return {"round":2462,"signed_area_is_observed_area_lipschitz_bound":round(slope_bound,12),
            "calibrated_weight_per_receipt":w,"source_off_area":round(area(0,0),15),
            "placement":{str((i,j)):round(area(i,j),15) for i,j in ((3,0),(2,1),(1,2))},
            "fixed_total_placement_gap":round(placement_gap,15),"quantum_tag":rows,
            "tagged_area_gap":round(gap,15),"tag_probability":round(tag_prob,12),
            "all_launch_area_gap":round(gap*tag_prob,15),
            "required_external_power_difference_below_for_half_gap":round(gap/2,15)}


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    replay=parser.parse_args().check
    result=main_result(json.loads((HERE/"inputs.json").read_bytes()))
    path=HERE/"results.json"
    if replay or path.exists():
        assert result==json.loads(path.read_bytes())
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print("2462 primary",hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()[:12])
