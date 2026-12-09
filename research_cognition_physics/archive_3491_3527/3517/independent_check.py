"""Full physical quadrupole lines for two countercirculating, opposite charges."""
import argparse
import cmath
import json
import math
from collections import defaultdict
from pathlib import Path


HERE = Path(__file__).resolve().parent


def combine(terms):
    out = defaultdict(complex)
    for coefficient, vec in terms:
        for key, value in vec.items():
            out[key] += coefficient * value
    return {k: v for k, v in out.items() if abs(v) > 1e-14}


def apply_cartesian(state, mode, frequency, momentum=False):
    out = defaultdict(complex)
    unit = 1j * math.sqrt(frequency/2) if momentum else 1 / math.sqrt(2*frequency)
    for key, val in state.items():
        raised = list(key)
        raised[mode] += 1
        out[tuple(raised)] += val * unit * math.sqrt(raised[mode])
        if key[mode]:
            lowered = list(key)
            lowered[mode] -= 1
            out[tuple(lowered)] += val * unit * (-1 if momentum else 1) * math.sqrt(key[mode])
    return dict(out)


def response(upper, handed):
    # Ordering: X=(x1+x2)/sqrt(2), Y=(y1-y2)/sqrt(2), Xh=(x1-x2)/sqrt(2), Yh=(y1+y2)/sqrt(2).
    root2 = math.sqrt(2)
    state = {(1,0,0,0): 1/root2, (0,1,0,0): handed * 1j/root2}
    frequency = (1,1,upper,upper)

    def lab(vec, axis, particle, momentum=False):
        tag = 1 if particle == 0 else -1
        low, high, low_sign, high_sign = (0, 2, 1, tag) if axis == "x" else (1, 3, tag, 1)
        return combine([(sign/root2, apply_cartesian(vec, mode, frequency[mode], momentum))
                        for mode,sign in ((low, low_sign), (high, high_sign))])

    def z(vec, particle, s):
        return combine([(1, lab(vec, "x", particle)), (1j*s, lab(vec, "y", particle))])

    angular = []
    for i in range(2):
        applied = combine([(1, lab(lab(state, "y", i, True), "x", i)),
                           (-1, lab(lab(state, "x", i, True), "y", i))])
        angular.append(sum(v.conjugate()*applied.get(k, 0.) for k,v in state.items()).real)
    mu = (angular[0]-angular[1])/2

    lines = defaultdict(float)
    channels = {}
    for c in (1,-1):
        for s in (1,-1):
            vec = combine([(1+c*q, z(z(state, i, s), i, s)) for i,q in enumerate((1,-1))])
            weights = defaultdict(float)
            for occupations, amplitude in vec.items():
                gap = sum(w*n for w,n in zip(frequency, occupations))-1
                weights[gap] += abs(amplitude)**2
            channels[f"c={c},h={s}"] = {str(k): v for k,v in sorted(weights.items())}
            for gap, weight in weights.items():
                lines[gap] += c*s*weight/4
    lines = {k:v for k,v in sorted(lines.items()) if abs(v)>2e-13}
    moment = sum(k*k*v for k,v in lines.items())
    assert abs(moment-32*mu)<1e-11
    assert abs(sum(k*k*v for k,v in lines.items() if k<=2)-8*handed)<1e-12
    assert all(abs(lines[k]-v*handed)<2e-12 for k,v in
               {0:-2,2:2,upper-1:-2/upper,upper+1:2/upper}.items())
    times = sorted({.02,.1,.25,.5,math.pi/upper,2*math.pi/upper})
    delays = []
    for delay in times:
        filtered = sum(v*abs(1-cmath.exp(-1j*w*delay))**2/delay**2 for w,v in lines.items())
        closed = (8*(math.sin(delay)/delay)**2
                  + 8*math.sin(upper*delay)*math.sin(delay)/(upper*delay**2))*handed
        assert abs(filtered-closed)<2e-12
        bound = delay**2/12 * sum(abs(v)*w**4 for w,v in lines.items())
        assert abs(filtered-moment) <= bound+1e-12
        delays.append({"delay":delay,"mixed_response":filtered,"apparent_moment":filtered/32,
                       "absolute_fourth_moment_error_bound":bound})
    return {"local_angular_momenta":angular,"orbital_moment":mu,"complete_second_mixed_moment":moment,
            "raw_spectral_weights":channels,"mixed_line_weights":{str(k):v for k,v in lines.items()},
            "finite_delay":delays}


def calculate():
    return {"units":"hbar=charge=m=omega_low=1; lab q=(+1,-1)",
            "mode_geometry":"x low center, y low relative; x high relative, y high center",
            "rows":{f"W={upper},hand={hand}":response(upper,hand)
                    for upper in (5,12,30) for hand in (1,-1)}}


def verify(a,b):
    if isinstance(a, dict):
        assert a.keys()==b.keys()
        for k in a:
            verify(a[k],b[k])
    elif isinstance(a, list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            verify(x,y)
    elif isinstance(a,(int,float)):
        assert math.isclose(a,b,rel_tol=4e-11,abs_tol=1e-12)
    else:
        assert a==b


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    path=HERE/"independent_results.json"
    result=calculate()
    if args.check:
        verify(result,json.loads(path.read_text(encoding="utf-8")))
        print("3517 independent quadrupole lines and two-pulse responses verified")
    else:
        path.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
