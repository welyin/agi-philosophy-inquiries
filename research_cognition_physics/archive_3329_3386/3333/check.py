"""Predict the fuzzy sphere's far-force ratio using local transverse work statistics."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def angular_matrices(n):
    m = np.arange(n) - (n-1)/2
    j = (n-1)/2
    raising = np.diag(np.sqrt((j - m[:-1]) * (j + m[:-1] + 1)), -1)
    return [(raising+raising.T)/2, (raising-raising.T)/(2j), np.diag(m)]


def potential(xs, radius):
    total = 0.
    for i, x in enumerate(xs):
        for y in xs[:i]:
            comm = x@y - y@x
            total += np.vdot(comm,comm).real
    return total/(2*radius)


def scalar_moments(n):
    # Exact moments for the standardized sum of n-1 independent uniforms.
    count = n-1
    c4, c6, c8 = -6/(5*count), 48/(7*count**2), -432/(5*count**3)
    kurt = 3+c4
    sixth = 15+15*c4+c6
    eighth = 105+210*c4+35*c4*c4+28*c6+c8
    variance = eighth - 4*kurt*sixth + 4*kurt**3 - kurt*kurt
    return kurt, variance


def force_ratio(kurt):
    deficit = 3-kurt
    return 1-25*deficit**2/(9*(3+5*deficit))


def per_rank(n, cfg, rng):
    spin = angular_matrices(n)
    identity = np.eye(n)
    cs = sum(matrix@matrix for matrix in spin)
    c = (n*n-1)/4
    assert np.max(abs(cs-c*identity)) < 1e-12
    u = cfg["light_front_energy_ratio"]
    radius, b = cfg["longitudinal_radius"], cfg["probe_separation"]
    amplitude = (2*u/c)**.25
    first = [amplitude*j for j in spin]
    xs = [np.pad(x, ((0,1),(0,1))).astype(complex) for x in first]
    xs[2][-1,-1] = b
    e = potential(xs, radius)
    assert abs(e*radius/n-u)<1e-13
    k = sum((x-(b if i==2 else 0)*identity)@(x-(b if i==2 else 0)*identity)
            for i,x in enumerate(first))
    v = rng.normal(size=n)+1j*rng.normal(size=n)
    v /= np.linalg.norm(v)
    dx = cfg["test_displacement"]
    bridge = np.zeros((n+1,n+1),complex)
    bridge[:-1,-1] = dx*v
    bridge[-1,:-1] = dx*v.conj()
    work = potential(xs+[bridge],radius)-e
    predicted = dx**2 * np.vdot(v,k@v).real/radius
    assert abs(work-predicted)<2e-11
    tr1 = np.trace(cs@cs).real
    tr2 = sum(np.trace(x@y@x@y).real for x in spin for y in spin)
    from_ordering = (2*tr1 + tr2)/(3*tr1)
    kurt, var = scalar_moments(n)
    infer = force_ratio(kurt)
    assert abs(infer-from_ordering)<1e-13
    return {"rank": n, "matrix_radius_rms": math.sqrt(c)*amplitude,
            "light_front_energy":e, "local_work":work, "kurtosis":kurt,
            "far_force_over_classical":from_ordering,
            "predicted_far_force_from_work":infer,
            "nominal_samples_for_3_se_from_gaussian": math.ceil(9*var/(3-kurt)**2)}


def haar_readout(cfg, rng):
    n=cfg["sample_reference_rank"]
    shots=cfg["sample_count"]
    spin=angular_matrices(n)
    vals=[]
    cross=[]
    for start in range(0,shots,1000):
        size=min(1000,shots-start)
        v=rng.normal(size=(size,n))+1j*rng.normal(size=(size,n))
        v/=np.linalg.norm(v,axis=1)[:,None]
        vals.extend(np.einsum("ij,j,ij->i",v.conj(),np.diag(spin[2]),v).real)
        cross.extend(np.sum(v.conj()*(v@spin[0].T),axis=1).real)
    z=np.asarray(vals)-np.mean(vals)
    x=np.asarray(cross)-np.mean(cross)
    moment2=np.mean(z**2)
    estimate=np.mean(z**4)/moment2**2
    fourth_cross=np.mean(z*z*x*x)/np.mean(z**4)
    kurt,var=scalar_moments(n)
    se=math.sqrt(var/shots)
    assert abs(estimate-kurt)<5*se and abs(fourth_cross-1/3)<.025
    return {"raw_kurtosis_sample":float(estimate),"asymptotic_se":se,
            "inferred_ratio_sample":force_ratio(estimate),
            "mixed_fourth_over_axial_fourth":float(fourth_cross)}


def calculate(cfg):
    rng=np.random.default_rng(cfg["seed"])
    rows=[per_rank(n,cfg,rng) for n in cfg["ranks"]]
    return {"ranks":rows,"independent_shots":haar_readout(cfg,rng),
            "acceleration_24_over_4_at_equal_u":
                rows[-1]["far_force_over_classical"]/rows[0]["far_force_over_classical"]}


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=2e-9,abs_tol=2e-11)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    data=calculate(cfg)
    output=HERE/"results.json"
    if parser.parse_args().check:
        assert same(data,json.loads(output.read_bytes()))
    else:
        output.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print("3333 direct matrix work, finite-rank far force and blind cumulant verified")
