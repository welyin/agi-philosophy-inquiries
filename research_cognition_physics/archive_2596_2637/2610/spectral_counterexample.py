"""Stationary collisionless photon spectra with equal stress at every radius."""
from pathlib import Path
import hashlib
import json
import math
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
width = .25
# For (1-((q-m)/w)^2)^2, integrate q^3 exactly on [m-w,m+w].
def cube_integral(m):
    return width * (16*m**3/15 + 3*m*width**2*16/105)

ratio = cube_integral(3) / cube_integral(5)
amp = .012

def bump(q, m):
    x = np.clip((q-m)/width, -1, 1)
    return (1-x*x)**2

def f0(q):
    return 1/np.expm1(q)

def f1(q):
    return f0(q) + amp*(bump(q,3)-ratio*bump(q,5))

def entropy(f):
    return np.log1p(f)+f*np.log1p(1/f)

def local_temperature(q, f):
    return q / np.log1p(1/f)

def integrals(n):
    nodes, weights = np.polynomial.legendre.leggauss(n)
    diff_energy = diff_entropy = 0.
    for center in (3,5):
        q=center + width*nodes
        a,b=f0(q),f1(q)
        assert np.all(b>0)
        diff_energy+=width*np.sum(weights * q**3 * (b-a))
        diff_entropy+=width*np.sum(weights * q**2 * (entropy(b)-entropy(a)))
    return diff_energy,diff_entropy

diff, ds=integrals(48)
assert abs(diff)<1e-13 and ds<0 and abs(ds-integrals(96)[1])<1e-13
for center in [1,2,4,6]:
    grid=np.linspace(center-.1,center+.1,13)
    assert np.array_equal(f0(grid),f1(grid))
temperatures = {}
for q in [1,2,3,4,5,6]:
    temperatures[str(q)]=round(float(local_temperature(q,f1(float(q)))),11)
assert temperatures["3"]>1.05 and temperatures["5"]<.96
out={"ratio_of_weighted_bumps":round(ratio,12),
     "stress_coefficient_change":round(float(diff),13),
     "dimensionless_kinetic_entropy_change":round(float(ds),12),
     "indicated_temperature_in_units_Tstar_over_lapse":temperatures,
     "target_mode_3_occupation_shift":amp,
     "absolute_error_each_for_disjoint_occupation_intervals_must_be_less_than":amp/2,
     "common_precalibration_windows_centers":[1,2,4,6],"halfwidth":.1}
f=HERE/"spectral_counterexample_results.json"
if "--check" in sys.argv:
    assert json.loads(f.read_text(encoding="utf-8"))==out
else:
    f.write_text(json.dumps(out,indent=2,sort_keys=True)+"\n",encoding="utf-8")
print("PASS",hashlib.sha256(f.read_bytes()).hexdigest()[:12])
