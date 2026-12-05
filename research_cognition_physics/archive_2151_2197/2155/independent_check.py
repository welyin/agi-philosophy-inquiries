"""Projected local emitters and actual two-boson returns on round S^3."""
import argparse
import hashlib
import itertools
import json
import math
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def real_tensor(v, n):
    """Symmetric traces removed in R^4; evaluated only through degree three."""
    def entry(idx):
        value = math.prod(v[i] for i in idx)
        if n == 2:
            i,j = idx
            value -= int(i == j)/4
        if n == 3:
            i,j,k = idx
            value -= ((i == j)*v[k]+(i == k)*v[j]+(j == k)*v[i])/6
        return value
    out = [entry(idx) for idx in itertools.product(range(4), repeat=n)]
    norm = math.sqrt(sum(q*q for q in out))
    return [q/norm for q in out]


def fock_bright(u, v):
    d = len(u)
    amps = []
    bright = []
    for i in range(d):
        for j in range(i,d):
            if i == j:
                amps.append(math.sqrt(2)*u[i]*v[i])
                bright.append(1/math.sqrt(d))
            else:
                amps.append(u[i]*v[j]+u[j]*v[i])
                bright.append(0)
    norm = sum(abs(a)**2 for a in amps)
    projected = abs(sum(a*b for a,b in zip(amps,bright)))**2
    return projected/norm, norm


def conditional(x):
    return 2*x/(1+x)


def result():
    m = 0.9919518726494999  # Same registered mass as the main resonant-radius examples.
    delta = 3*(1-m*m)
    emitted = []
    angle = math.pi/4
    for n in [1,2,3]:
        d = (n+1)**2
        radius = math.sqrt((4*n*(n+2)-6*15/8)/delta)
        for theta in [0.13,0.61,angle,1.09,2.07]:
            x = real_tensor([1,0,0,0],n)
            y = real_tensor([math.cos(theta),math.sin(theta),0,0],n)
            s = sum(a*b for a,b in zip(x,y))
            exact = math.sin((n+1)*theta)/((n+1)*math.sin(theta))
            assert math.isclose(s,exact,abs_tol=1e-13)
            u = [1]+[0]*(d-1)
            v = [s,math.sqrt(max(0,1-s*s))]+[0]*(d-2)
            w, norm = fock_bright(u,v)
            assert math.isclose(d*w,conditional(s*s),abs_tol=1e-13)
            assert math.isclose(d*w*norm/2,s*s,abs_tol=1e-13)
        u = [1/math.sqrt(2),1j/math.sqrt(2)]+[0]*(d-2)
        w_opt,_ = fock_bright(u,[a.conjugate() for a in u])
        w_dark,_ = fock_bright(u,u)
        assert math.isclose(w_opt,2/d) and w_dark < 1e-15
        sz = [F(1,2),F(1,9),F(0)][n-1]
        emitted.append({"n":n,"dimension":d,"resonant_radius":round(radius,8),
                        "proper_geodesic_source_distance":round(radius*angle,8),
                        "same_site_bright_fraction":str(F(1,d)),
                        "separated_bright_fraction":str(conditional(sz)/d),
                        "prepared_pair_relative_return":str(conditional(sz)),
                        "weak_two_source_attempt_relative_return":str(sz),
                        "sharp_independent_mode_upper":str(F(2,d)),
                        "two_particle_shell_mixed_fraction":str(F(2,d*(d+1))),
                        "forced_independent_uniform_real_index_fraction":str(F(1,d*d))})
    # Correct R1 measurement and independent angular registration across shell runs.
    err = F(1,100)
    geo = F(2,1000)
    l,h = F(2,3)-err, F(2,3)+err
    lo,hi = l/(2-l)-geo, h/(2-h)+geo
    assert F(1,4) < lo < F(1,2) < hi
    r2 = [conditional(((4*z-1)/3)**2) for z in (lo,hi)]
    # Monotonic bound on squared factor and |x|, rather than combining arbitrary signs.
    r3max = conditional(hi*max((2*lo-1)**2,(2*hi-1)**2))
    def down(x):
        return math.floor(x*10**8)/10**8
    def up(x):
        return math.ceil(x*10**8)/10**8
    return {"registered_angle_pi_units":"1/4","spherical_shells":emitted,
            "finite_transfer":{"accepted_R1_abs_error":float(err),
                "max_relative_registration_angle_error_rad":float(geo),
                "R2_true_enclosure":[down(r2[0]),up(r2[1])],
                "R3_true_upper":up(r3max),
                "future_absolute_reading_budget":0.005,
                "R2_measured_enclosure":[down(r2[0]-F(5,1000)),up(r2[1]+F(5,1000))],
                "R3_measured_upper":up(r3max+F(5,1000))}}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check",action="store_true")
    args = ap.parse_args()
    blob = (json.dumps(result(),ensure_ascii=False,indent=2)+"\n").encode()
    target = ROOT/"independent_results.json"
    if args.check:
        if target.read_bytes().replace(b"\r\n",b"\n") != blob:
            raise SystemExit("Stored independent results differ")
    else:
        target.write_bytes(blob)
    print("2155 independent PASS",hashlib.sha256(blob).hexdigest()[:12])


if __name__ == "__main__":
    main()
