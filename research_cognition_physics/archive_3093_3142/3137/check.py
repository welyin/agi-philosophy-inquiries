"""One internal feedback oscillator, two absolute shear ports, and one hidden-mode check."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def modes(old, cfg, order):
    m, M, b = old["light_mass"], old["heavy_mass"], old["heavy_pole_weight_in_A"]
    a = 1-b
    rows = [(m,m,[a,b]), (M,M,[b,a]), (m,M,[math.sqrt(2*a*b),-math.sqrt(2*a*b)])]
    xi, wt = np.polynomial.legendre.leggauss(order)
    u = (xi+1)/2
    energies, amplitudes = [], []
    upper = cfg["band_end_mass_squared"]
    for mi,mj,e in rows:
        low = (mi+mj)**2
        s = low+(upper-low)*u*u
        speed = np.sqrt((1-low/s)*(1-(mi-mj)**2/s))
        form = (1-s/upper)**cfg["form_factor_power"]
        measure = wt*(upper-low)*u * s*s*speed**5/(1920*math.pi**2)
        energies.extend(s)
        amplitudes.extend(np.sqrt(measure)[:,None] * form[:,None] * np.array(e))
    return np.array(energies), np.array(amplitudes)


def solve(old, cfg, order):
    energies, w = modes(old,cfg,order)
    common = w.sum(axis=1)
    cross = w.T @ (common/energies)
    static = cross.sum()
    norm = (common/energies) @ (common/energies)
    g2 = cfg["core_mass_squared"]/static
    core = g2*static
    def finite_pi(t):
        return t * np.sum(common**2/(energies*(energies-t)))
    def root(delta, g, h=0.):
        mh = cfg["hidden_mass_squared"]
        def cost(t):
            return t + g*finite_pi(t) + h*t/(mh*(mh-t))
        lo,hi = 0.,min(delta, .999*min(energies.min(),mh))
        assert cost(hi) >= delta
        for _ in range(75):
            mid = (hi+lo)/2
            if cost(mid)<delta:
                lo=mid
            else:
                hi=mid
        return (lo+hi)/2
    def matrix(delta):
        mat = np.diag(np.append(energies,core+delta))
        mat[-1,:-1] = mat[:-1,-1] = -math.sqrt(g2)*common
        return mat
    # Simulated calibration uses the independent full oscillator spectrum.
    d1, d2 = cfg["calibration_detuning"],cfg["held_out_detuning"]
    t1 = float(np.linalg.eigvalsh(matrix(d1))[0])
    recovered = (d1-t1)/finite_pi(t1)
    assert np.isclose(recovered,g2,rtol=1e-10)
    t2 = root(d2,recovered)
    assert np.isclose(t2,np.linalg.eigvalsh(matrix(d2))[0],rtol=1e-10)
    values, vectors = np.linalg.eigh(matrix(0))
    assert abs(values[0])<1e-11 and values[1]>3.99
    amplitudes = w.T @ vectors[:-1,0]
    measured = np.outer(amplitudes,amplitudes)
    pole = np.outer(cross,cross)/(norm+1/recovered)
    assert np.allclose(measured,pole,rtol=1e-11)
    h2 = cfg["hidden_share_of_calibration"]*(d1-t1)*cfg["hidden_mass_squared"]*(
           cfg["hidden_mass_squared"]-t1)/t1
    alt = recovered*(1-cfg["hidden_share_of_calibration"])
    assert abs(root(d1,alt,h2)-t1)<1e-11
    altpole = np.outer(cross,cross)/(norm+(1+h2/cfg["hidden_mass_squared"]**2)/alt)
    # Positive interval: core fraction plus the two-particle fraction equals one.
    core_fraction = 1/(1+g2*norm)
    assert np.isclose(core_fraction, vectors[-1,0]**2)
    return {"calibration_pole_squared":t1,"held_out_pole_squared":t2,
           "static_common":static,"second_inverse_moment":norm,
           "feedback_strength_g_squared":g2,"internal_core_norm_fraction":core_fraction,
           "absolute_pole_matrix":pole.tolist(),
           "B_over_A_emission_same_gap_and_gain":pole[1,1]/pole[0,0],
           "inferred_coupling_ratio_B_over_A":cross[1]/cross[0],
           "instantaneous_feedback_over_dynamic_strength":1/(1-core_fraction),
           "hidden_mode_held_out_pole_squared":root(d2,alt,h2),
           "hidden_mode_pole_strength_fraction":altpole[0,0]/pole[0,0]}


def tidy(x):
    if isinstance(x,dict):
        return {k:tidy(v) for k,v in x.items()}
    if isinstance(x,list):
        return [tidy(v) for v in x]
    return float(format(x,".8g")) if isinstance(x,float) else x


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    cfg = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    old = json.loads((HERE/cfg["precursor"]).read_text(encoding="utf8"))
    data = tidy(solve(old,cfg,32))
    assert data == tidy(solve(old,cfg,48))
    if args.check:
        assert json.loads((HERE/"results.json").read_text(encoding="utf8")) == data
        print("3137 main OK")
    else:
        print(json.dumps(data,indent=2))
