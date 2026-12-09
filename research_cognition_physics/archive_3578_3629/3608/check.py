import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT = "results.json"

from numpy.polynomial.legendre import leggauss

def loop(t, regulator, order):
    pt,wt=leggauss(order)
    u=(pt+1)/2; w=wt/2
    a=u*(1-u)
    if regulator==0:
        kernel=w@(1/(1+a*t*t))
        F=kernel/2
        fermion=kernel/3
        theta=np.pi*(pt+1)/4
        delta=t*np.sqrt(a)
        # y=(1-x)/x= t sqrt(u(1-u)) tan(theta), analytic Jacobian.
        defect=w@(delta*((1+delta[:,None]*np.tan(theta)[None,:])**-4@(wt*np.pi/4)))
        total=defect-w@(a*t*t/(1+a*t*t))/3
        photon=defect-1/3
    else:
        x=u[None,:]
        d=(1-x)**2+regulator**2*x
        df=d+a[:,None]*t*t*(1-x)**2
        db=d+a[:,None]*t*t*x**2
        # Use the subtracted integrand for the small finite-Q sum.
        coefficient=x**2*(1-x)**2
        fermion=w@((coefficient/df)@w)
        photon=-(w@((coefficient/db)@w))
        total=w@((coefficient*(a[:,None]*t*t*(2*x-1))/(df*db))@w)
        F=w@((x*(1-x)**2/df)@w)
    np.testing.assert_allclose(total,fermion+photon,atol=2e-14)
    return dict(t=t,pauli=F,fermion_B=fermion,photon_B=photon,total_B=total,
                B_over_t=total/t if t else 0.,B_over_static_pauli_massless=2*total)


def zero_curvature(reg,order):
    nodes,weights=leggauss(order)
    x=(nodes+1)/2
    base=(1-x)**2+reg**2*x
    return weights@(x*x*(1-x)**2*(2*x-1)/base**2)/12

def gap_comparison(cfg):
    order=cfg["orders"][-1]
    gap=cfg["photon_regulators_in_electron_masses"][1]
    two=np.array([gap/2,gap*2])
    columns=np.array([[loop(0,g,order)["pauli"],zero_curvature(g,order)] for g in two]).T
    goal=np.array([loop(0,gap,order)["pauli"],zero_curvature(gap,order)])
    weights=np.linalg.solve(columns,goal)
    assert min(weights)>0
    probes=[]
    for t in [.03,.09,.3]:
        singles=loop(t,gap,order)["total_B"]
        mixture=weights@np.array([loop(t,g,order)["total_B"] for g in two])
        probes.append(dict(t=t,single=singles,mixed=mixture,relative_change=mixture/singles-1.))
    u,wu=leggauss(order); u=(u+1)/2;wu/=2
    ratios=[.5,1,3,8]; curves=[]
    # Endpoint-adapted quadrature: y=(1-x)/x=rho*tan(theta), retaining exact denominators.
    angle=np.pi*(u/2); scale=.0001
    y=scale*np.tan(angle); xx=1/(1+y)
    measure=wu*(np.pi/2)*scale/(np.cos(angle)*(1+y))**2
    base=(1-xx)**2+scale**2*xx
    for r in ratios:
        t=r*scale; term=u[:,None]*(1-u[:,None])*t*t
        df=base+term*(1-xx)**2; db=base+term*xx**2
        integral=wu@((xx**2*(1-xx)**2*(2*xx-1)*term/(df*db))@measure)
        limit=np.pi/2*(wu@(np.sqrt(1+u*(1-u)*r*r)-1))
        assert abs(integral/scale/limit-1)<.02
        curves.append(dict(t_over_reg=r,scaled_exact=integral/scale,asymptotic=limit))
    return dict(calibration=[float(v) for v in goal],two_gap_weights=weights.tolist(),
                two_gaps=two.tolist(),finite_probes=probes,small_registered_gap=scale,crossover=curves)


def compute(cfg):
    results=[]
    for regulator in cfg["photon_regulators_in_electron_masses"]:
        vals=[loop(t,regulator,cfg["orders"][-1]) for t in cfg["momenta_in_electron_masses"]]
        for t,row in zip(cfg["momenta_in_electron_masses"],vals):
            test=loop(t,regulator,cfg["orders"][0])
            np.testing.assert_allclose([test[k] for k in ("pauli","total_B")],[row[k] for k in ("pauli","total_B")],atol=1e-7)
        results.append(dict(regulator=regulator,rows=vals))
    massless=results[0]["rows"]
    np.testing.assert_allclose([r["fermion_B"]/r["pauli"] for r in massless],2/3)
    np.testing.assert_allclose(massless[1]["B_over_t"],np.pi**2/16,rtol=.002)
    fixed=cfg["captured_photon_weight"]
    weighted=[r["fermion_B"]+fixed*r["photon_B"] for r in massless]
    return dict(gap_test=gap_comparison(cfg),cases=results,one_loop_slope=np.pi**2/16,
                a_fixed_source_mix_B=weighted,source_mix_intercept_over_static_F2=weighted[0]/massless[0]["pauli"])


def compare(actual, saved):
    if isinstance(actual, dict):
        assert actual.keys() == saved.keys()
        for key in actual:
            compare(actual[key], saved[key])
    elif isinstance(actual, list):
        assert len(actual) == len(saved)
        for x, y in zip(actual, saved):
            compare(x, y)
    else:
        np.testing.assert_allclose(actual, saved, rtol=2e-7, atol=1e-8)


if __name__ == "__main__":
    result = compute(json.loads((HERE / "inputs.json").read_bytes()))
    output = HERE / OUTPUT
    if "--check" in sys.argv:
        compare(result, json.loads(output.read_bytes()))
    else:
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
