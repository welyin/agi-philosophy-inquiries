"""Independent imaginary-frequency quadrature and zero-energy radial scattering audit."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OLD = json.loads((HERE.parent/"3710"/"independent_results.json").read_text(encoding="utf8"))


def spectral_response(u, lines):
    return sum(a/(1+(u/w)**2) for w,a in lines)


def integrate(a,b):
    # Split in the logarithmic frequency coordinate, retaining both tails.
    nodes, weights = np.polynomial.legendre.leggauss(48)
    cuts = [0,0.03,0.1,0.3,1,3,10,30,100,300,1000]
    out = 0.
    for lo,hi in zip(cuts,cuts[1:]):
        u = (nodes+1)*(hi-lo)/2 + lo
        out += np.dot(weights,spectral_response(u,a)*spectral_response(u,b))*(hi-lo)/2
    s = (1+nodes)/(2*cuts[-1])
    out += np.dot(weights,spectral_response(1/s,a)*spectral_response(1/s,b)/s**2)/(2*cuts[-1])
    return float(out * 3/math.pi)


def data(atom):
    info = OLD["independent_inputs"][atom]
    old = OLD["species"][atom]
    center = old["principal_E_au_and_static_weight"]
    low, high = [], []
    for (w,a), (_,tau,err) in zip(center,info["lines"]):
        low.append((w,a*tau/(tau+err)))
        high.append((w,a*tau/(tau-err)))
    return {"low":low,"high":high,"center":center,"edge": info["next_cutoff"]/219474.63136,
            "B_bounds":old["tail_conditional_lower_TRK_upper"],
            "C":info["C6"],"examples":[center+x["extra_lines_E_au_and_static_weight"]
                          for x in old["examples_with_equal_C6_and_equal_TRK_sum"]]}


def audit_dispersion():
    k, cs = data("K"),data("Cs")
    ck,uk = k["C"]
    cc,uc = cs["C"]
    high = math.sqrt((ck+uk)*(cc+uc))
    low = integrate(k["low"],cs["low"])
    lower = integrate(k["low"]+[(k["edge"],k["B_bounds"][0])],
                      cs["low"]+[(cs["edge"],cs["B_bounds"][0])])
    # Lower Darboux sum for the squared, normalized response difference.
    # Compare a monotone lower envelope at right endpoints to an upper at the left.
    grid = np.linspace(0,.12,2401)
    def norm_bounds(p):
        tot, err = p["C"]
        lower = (spectral_response(grid[1:],p["low"])
                 +p["B_bounds"][0]/(1+(grid[1:]/p["edge"])**2))/math.sqrt(tot+err)
        upper = (spectral_response(grid[:-1],p["high"])+p["B_bounds"][1])/math.sqrt(tot-err)
        return lower,upper
    kl, kh = norm_bounds(k)
    cl, ch = norm_bounds(cs)
    differences = np.maximum(0,np.maximum(cl-kh,kl-ch))
    deficit = 3/(2*math.pi)*float(np.dot(np.diff(grid),differences**2))
    assert 0 < deficit < 1
    examples = [[integrate(ks,ce) for ce in cs["examples"]] for ks in k["examples"]]
    for d in k,cs:
        for ex in d["examples"]:
            assert abs(integrate(ex,ex)-d["C"][0])<2e-8
    return {"one_box_D_only_lower":low,"pointwise_TRK_lower":lower,
            "cauchy_upper":high,"strict_upper_with_TRK":high*(1-deficit),
            "loss_from_strict_cauchy_audit":high*deficit,"cross_examples_K_rows":examples}


def bessel(nu,z):
    term = (z/2)**nu/math.gamma(nu+1)
    parts = [term]
    for j in range(1,100):
        term *= -(z*z/4)/(j*(nu+j))
        parts.append(term)
        if abs(term)<1e-18:
            break
    return math.fsum(parts)


def exact_length(core):
    z = 0.5/core**2
    return math.gamma(.75)/(2*math.gamma(1.25))*bessel(-.25,z)/bessel(.25,z)


def integrate_radial(core):
    # R scaled by beta6; zero-energy hard wall has u=0, u'=1 at core.
    r,u,v = core,0.,1.
    for limit, maxstep in [(1.,.0001),(5.,.002),(100.,.04)]:
        count = math.ceil((limit-r)/maxstep)
        h = (limit-r)/count
        for _ in range(count):
            a = -u/r**6
            b = -(u+h*v/2)/(r+h/2)**6
            c = -(u+h*(v+h*a/2)/2)/(r+h/2)**6
            d = -(u+h*(v+h*b/2))/(r+h)**6
            u += h*(v+2*(v+h*a/2)+2*(v+h*b/2)+(v+h*c))/6
            v += h*(a+2*b+2*c+d)/6
            r += h
    return r-u/v


def calculate():
    spectral = audit_dispersion()
    # Choose a common coefficient within the witness family; no experimental C6 input.
    c6 = spectral["cross_examples_K_rows"][0][0]
    mass = json.loads((HERE.parent/"3708"/"inputs.json").read_text(encoding="utf8"))
    mu = 1822.88848621/(1/mass["K39_mass_u"]+1/mass["Cs133_mass_u"])
    beta = (2*mu*c6)**.25
    walls = []
    for core in (.20,.205,.21):
        exact = beta*exact_length(core)
        numeric = beta*integrate_radial(core)
        assert abs(exact-numeric)<.001
        walls.append({"core_in_beta6":core,"core_a0":core*beta,"a_a0":exact,
                      "radial_ODE_a_a0":numeric,"zero_energy_cross_section_a0_squared":4*math.pi*exact**2})
    return {"dispersion":spectral,"same_C6_for_scattering":c6,"beta6_a0":beta,
            "mean_vdw_length_a0":2*math.pi*beta/math.gamma(.25)**2,"hard_walls":walls,
            "held_out_loss_fields_G_and_older_calculated_resonance_G":[[315.551,.002,319.35],[299.562,.004,304.62]],
            "2025_fitted_singlet_triplet_a0":[[-29.2,.8],[77.7,.2]]}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    else:
        assert math.isclose(a,b,rel_tol=2e-9,abs_tol=1e-9)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    result=calculate()
    if args.check:
        compare(result,json.loads((HERE/"independent_results.json").read_text(encoding="utf8")))
        print("3712 integral and same-tail radial-scattering checks passed")
    else:
        print(json.dumps(result,indent=2))
