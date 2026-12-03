"""Tensor source and Dirac calibration, followed by exact four-mode elimination."""
import argparse
from fractions import Fraction as F
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def stored(name):
    return json.loads((HERE/name).read_bytes())


def lagrange(nodes, target):
    return [math.prod(F(target-y, x-y) for y in nodes if y != x) for x in nodes]


def dirac_breit(k, mass):
    ident = np.eye(2)
    zero = np.zeros((2,2))
    sx, sy, sz = (np.array(x) for x in ([[0,1],[1,0]], [[0,-1j],[1j,0]], [[1,0],[0,-1]]))
    gamma0 = np.diag([1,1,-1,-1])
    gamma = [gamma0] + [np.block([[zero,s],[-s,zero]]) for s in (sx,sy,sz)]
    spin = np.array([1.,1.])/math.sqrt(2)
    energy = math.hypot(mass, k/2)
    def spinor(px):
        return np.r_[math.sqrt(energy+mass)*spin, px*(sx@spin)/math.sqrt(energy+mass)]
    bra = spinor(k/2).conj() @ gamma0
    current = np.real_if_close([bra @ g @ spinor(-k/2) for g in gamma])
    assert np.allclose(current, [2*mass,0,0,0])
    assert np.isclose(bra @ spinor(-k/2),2*energy)
    return energy


def probe_difference(k, probe_mass, transverse, tensor):
    star = dirac_breit(k,probe_mass)
    ratio = transverse/star
    gamma = math.sqrt(1+ratio*ratio)
    signals = []
    for axis in (2,3):
        readings = []
        for sign in (-1,1):
            u = np.array([gamma,0.,0.,0.])
            u[axis] = sign*ratio
            readings.append(u @ tensor @ u)
        signals.append(sum(readings)/2)
    return (signals[0]-signals[1])/ratio**2


def run():
    cfg = stored("inputs.json")
    m, heavy = stored(cfg["original_box"])["positive_masses_scalar_dirac"]
    transverse = cfg["source_transverse_momentum"]
    assert transverse == stored(cfg["shear"])["shear_end"] == 4
    nlist, stretch = cfg["lattice_settings"], cfg["longitudinal_stretch"]
    before = stored(cfg["source_extension"])
    assert nlist[:3] == before["longitudinal_labels"]
    assert cfg["probe_transverse_momentum"] == before["dirac_transverse_momentum"]
    assert max(nlist)/stretch <= before["maximum_longitudinal_probe_half_band"]
    assert max(nlist)/before["marked_length_factor"] > before["maximum_longitudinal_probe_half_band"]
    assert (-1+2*transverse) == nlist[-1]
    diag = np.diag([-1.,1.,1.,1.])
    ulist=[n*n for n in nlist]
    for n in nlist:
        k=2*n/stretch
        energy=math.sqrt(m*m+transverse**2+(k/2)**2)
        p=np.array([-energy,-k/2,transverse,0.])
        other=p.copy()
        other[1]=k/2
        q=other-p
        for improvement in (0., 1/8, 1/6, -.7):
            source=(np.outer(p,other)+np.outer(other,p))/2+k*k*diag/4
            source+=improvement*(np.outer(q,q)-k*k*diag)
            metric_response=(source-diag*np.trace(diag@source)/2)/k**2
            for offset in (0., 2.75):
                observed=probe_difference(k,heavy,cfg["probe_transverse_momentum"],metric_response+diag*offset)
                assert math.isclose(observed*k*k/transverse**2,1.,abs_tol=1e-12)
    intercept = lagrange(ulist[:3],0)
    holdout = lagrange(ulist[:3],ulist[-1])
    errors = F(str(cfg["normalized_response_abs_error_per_mode"]))
    rbound = 20*errors/(1-errors*sum(map(abs,intercept)))
    max_x = 49*rbound/(F(1024,5)-rbound)
    modes = []
    for pole_shift in (F(0),F(1,50),F(1)):
        # Reference amplitude units are fixed before the trials.
        b,c = [F(str(z)) for z in cfg["example_contact_coefficients_in_scaled_u"]]
        y=[cfg["example_response_residue"]*F(u,u+pole_shift) + b*u+c*u*u for u in ulist]
        fitted = sum(w*val for w,val in zip(intercept,y))
        residual = y[-1]-sum(w*val for w,val in zip(holdout,y))
        assert residual/fitted == F(1024,5)*pole_shift/(49+pole_shift)
        modes.append(dict(x=str(pole_shift),estimated_intercept=round(float(fitted),9),
                          residual=round(float(residual),9),residual_over_intercept=round(float(residual/fitted),9)))
    # A finite polynomial including only regular contacts reproduces a pure pole at all four points.
    def regular_y(u):
        return 1-math.prod(1-F(u,z) for z in ulist)
    assert all(regular_y(z)==1 for z in ulist) and regular_y(0)==0
    return dict(intercept_weights=list(map(str,intercept)),fourth_mode_weights=list(map(str,holdout)),
                q_squared=[(2*n/stretch)**2 for n in nlist],example_rows=modes,
                effective_mass_squared_over_first_q_squared_upper=math.ceil(float(max_x)*1e8)/1e8,
                finite_data_regular_competitor_Y_at_n9=str(regular_y(81)),
                error_gain_intercept=str(sum(map(abs,intercept))),error_gain_residual=20)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=run()
    output=HERE/"results.json"
    if args.check:
        assert result==json.loads(output.read_bytes())
    else:
        output.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print("1911: four finite tensor modes, common-contact cancellation and range ambiguity checked")
