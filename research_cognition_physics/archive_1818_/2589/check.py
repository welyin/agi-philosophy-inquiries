"""Check the finite dressed charge transition and the two material dispersions."""
import argparse
import cmath
import hashlib
import json
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
AX, AY, DIAG = (1, 0), (0, 1), (1, 1)


def spectrum(k, weights):
    return sum(2*w*(1-math.cos(d[0]*k[0]+d[1]*k[1])) for d,w in weights.items())


def lower(lam, spec):
    s, g, delta = (spec[name] for name in ("s", "eta", "delta"))
    matrix = np.array([[s*lam, g*lam], [g*lam, delta+s*lam]])
    value = s*lam+(delta-math.hypot(delta, 2*g*lam))/2
    assert abs(np.linalg.eigvalsh(matrix)[0]-value) < 2e-13
    return value


def finite_graph_residual(n, indices, weights):
    k = np.array(indices)*2*math.pi/n
    x, y = np.indices((n,n))
    wave = np.exp(1j*(k[0]*x+k[1]*y))/n
    laplacian = np.zeros_like(wave)
    for (dx,dy), w in weights.items():
        laplacian += w*(2*wave-np.roll(wave,(dx,dy),axis=(0,1))
                        -np.roll(wave,(-dx,-dy),axis=(0,1)))
    return float(np.linalg.norm(laplacian-spectrum(k,weights)*wave))


def charge_step(unit):
    # Fluxes are oriented B->x, B->y, x->y; divergence is incoming minus outgoing.
    records = {}
    for sign in [-1, 1]:
        rows = [(sign,0,0,1,"x"),(sign,0,sign,0,"y"),(0,sign,0,1,"y")]
        verify = []
        for ex,ey,exy,work,site in rows:
            charges = (-(ex+ey),ex-exy,ey+exy)
            expected = (-sign, sign if site=="x" else 0, sign if site=="y" else 0)
            field = unit*(ex**2+ey**2+exy**2)
            assert charges == expected and abs(field+unit*work-2*unit)<1e-13
            verify.append({"C_at":site,"flux":[ex,ey,exy],"field_J":field,"work_J":unit*work})
        # The compensating operation between middle and final configurations has zero divergence.
        records[str(sign)] = verify
    return records


def bounded_curvature(theta, direction, weights, spec):
    t2 = sum(w*(d[0]*direction[0]+d[1]*direction[1])**2 for d,w in weights.items())
    t4 = sum(w*(d[0]*direction[0]+d[1]*direction[1])**4 for d,w in weights.items())
    k = theta*np.asarray(direction)
    true_quadratic = spec["s"]*t2
    estimate = lower(spectrum(k, weights), spec)/theta**2
    bound = theta**2*(spec["s"]*t4/12+spec["eta"]**2*t2**2/spec["delta"])
    assert abs(estimate-true_quadratic) <= bound+1e-12
    return {"finite_E_over_theta_sq":estimate,"quadratic":true_quadratic,"error_bound":bound}


def clean(obj):
    if isinstance(obj, dict):
        return {k:clean(v) for k,v in obj.items()}
    if isinstance(obj, list):
        return [clean(v) for v in obj]
    if isinstance(obj, (float,np.floating)):
        r=round(float(obj),10)
        return 0.0 if r==0 else r
    return obj


def calculate():
    data = json.loads((ROOT/"inputs.json").read_text(encoding="utf-8"))
    n = data["size"][0]
    spec = data["species"]
    bare = {AX:1, AY:1}
    updated = {AX:1, AY:2}
    h = data["tilted_bond_exchange_fraction"]
    tilted = {AX:1-h, AY:1-h, DIAG:h}
    def series(ids, weights, material):
        return [lower(spectrum(np.asarray(i)*2*math.pi/n,weights),spec[material]) for i in ids]
    p = data["positive_momentum_indices_after"]
    q = data["challenge_momentum_indices"]
    positive = {s:series(p,updated,s) for s in spec}
    for values in positive.values():
        assert max(values)-min(values) < 1e-13
    negative = {"A_all_u":series(q,bare,"A"), "C_u0":series(q,bare,"C"),
                "C_u1_directional":series(q,updated,"C"),"C_u1_tilted":series(q,tilted,"C")}
    errs = [finite_graph_residual(n,i,w) for i in p+q for w in (bare,updated,tilted)]
    assert max(errs) < 1e-12
    c = negative["C_u1_directional"]
    d = negative["C_u1_tilted"]
    assert abs(d[0]-d[1])<1e-13 and abs(d[2]-d[3])>0.8
    theta = data["small_step_index"]*2*math.pi/n
    curvature = {s:{str(v):bounded_curvature(theta,v, updated if s=="C" else bare,spec[s])
                    for v in ((1,0),(0,1))} for s in spec}
    kappa = spec["C"]["s"]/(spec["A"]["s"]-abs(spec["A"]["eta"]))
    return clean({"round":2589,"positive_lower_band_energies_J":positive,
                  "counter_energies_J":negative,
                  "directional_C_finite_y_to_x":c[1]/c[0],
                  "tilted_C_diagonal_signed_difference_J":d[2]-d[3],
                  "small_step_quadratic_audit":curvature,
                  "max_finite_graph_fourier_error":max(errs),
                  "equal_A_to_C_error_gain_ceiling":kappa,
                  "C_pair_difference_observed_limit_J":data["equal_A_energy_bound_J"]*kappa+
                       2*data["C_read_bound_each_J"],
                  "registered_charge_and_work_per_address_edge":charge_step(data["gauge"]["edge_cost_J"]),
                  "gauge_resources_for_nearest_lattice": {
                      "n_sites_and_spokes":n*n,"undirected_periodic_edges":2*n*n,
                      "extra_diagonal_edges_in_tilted_model":n*n,
                      "work_quanta_for_one_serial_edge":1}})


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    result=(json.dumps(calculate(),ensure_ascii=False,indent=2)+"\n").encode("utf-8")
    target=ROOT/"results.json"
    if args.check:
        if not target.exists() or target.read_bytes()!=result:
            raise SystemExit("stored results differ")
    else:
        target.write_bytes(result)
    print(hashlib.sha256(result).hexdigest()[:12])
