"""Gravitating Abelian Higgs BPS vortex, unit proper radial coordinate x=evr."""
import argparse
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
P = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
GAMMA = P["gamma_8piGv2"]


def rhs(x, y, n):
    # y = (log(H/x**n), n-P, C-x), regular at the symmetry axis.
    if x == 0.0:
        return (0., 0., 0.)
    logh, flux, shift = y
    h = x**n * math.exp(logh)
    c = x + shift
    return ((-flux-n*shift/x)/c, c*(1-h*h), -GAMMA*(flux+(n-flux)*h*h))


def advance(x, y, step, n):
    k = rhs(x,y,n)
    l = rhs(x+step/2, tuple(z+step*a/2 for z,a in zip(y,k)), n)
    m = rhs(x+step/2, tuple(z+step*a/2 for z,a in zip(y,l)), n)
    o = rhs(x+step, tuple(z+step*a for z,a in zip(y,m)), n)
    return tuple(z+step*(a+2*b+2*c+d)/6 for z,a,b,c,d in zip(y,k,l,m,o))


def integrate(n, amplitude, step, outer, record=False):
    y = (math.log(amplitude), 0., 0.)
    rows = [y]
    for j in range(1, round(outer/step)+1):
        y = advance((j-1)*step, y, step, n)
        x = j*step
        h = x**n * math.exp(y[0])
        if not record:
            if h >= 1:
                return 1.
            if y[1] >= n:
                return -1.
        else:
            rows.append(y)
    if record:
        return rows
    # H'/(1-H) -> sqrt(2); impose the leading decaying tail at the finite outer point.
    return (n-y[1])*h/(outer+y[2]) - math.sqrt(2)*(1-h)


def solve(n, step, outer):
    lo, hi = .05, 2.
    assert integrate(n, lo, step, outer) < 0 < integrate(n, hi, step, outer)
    for _ in range(P["bisect_steps"]):
        mid = (lo+hi)/2
        if integrate(n, mid, step, outer)>0:
            hi = mid
        else:
            lo = mid
    rows = integrate(n,(lo+hi)/2,step,outer,True)
    shell_energy = []
    samples = {}
    needed = set(P["x_samples"]) | {2*P["other_e"]/P["e"]}
    for j, (logh, flux, shift) in enumerate(rows):
        x = j*step
        h = x**n * math.exp(logh)
        c = x + shift
        residual = n-flux
        hprime = residual*h/c if x else (math.exp(logh) if n==1 else 0.)
        b = 1-h*h
        energy = 2*hprime**2+b*b
        shell_energy.append(c*energy)
        if x not in needed:
            continue
        frac = (flux+residual*h*h)/n
        quad = step/3*(shell_energy[0]+shell_energy[j]
                       +4*sum(shell_energy[1:j:2])+2*sum(shell_energy[2:j:2]))
        assert abs(quad/n-frac)<2e-6, (n,x,step,quad/n,frac)
        samples[x] = {"H":h, "B_over_signed_ev2":b, "flux_fraction":flux/n,
                      "energy_fraction":frac, "area_integral_energy_fraction":quad/n,
                      "dimensionless_radius_of_circle":c, "proper_circumference":2*math.pi*c/(P["e"]*P["v"]),
                      "slope":1-GAMMA*n*frac, "rho_over_e2v4":energy}
    rings = {}
    for r,t in P["ring_pairs"]:
        s = (samples[t]["dimensionless_radius_of_circle"]-samples[r]["dimensionless_radius_of_circle"])/(t-r)
        rings[f"{r}-{t}"] = {"slope":s,"deficit_from_two_circumferences":2*math.pi*(1-s)}
    return samples, rings


def compute():
    all_cases = {}
    for n in sorted(set(map(abs,P["windings"]))):
        runs = [solve(n,*params) for params in P["numeric_runs"]]
        samples,rings = runs[-1]
        changes = []
        for approx,_ in runs[:-1]:
            changes.append(max(abs(summary[field]-approx[x][field])
                               for x,summary in samples.items() for field in summary))
        assert max(changes)<2e-5
        all_cases[str(n)] = {"tension":2*math.pi*n*P["v"]**2, "abs_flux":2*math.pi*n/P["e"],
                             "asymptotic_deficit":2*math.pi*GAMMA*n,
                             "asymptotic_slope":1-GAMMA*n, "samples":{str(x):s for x,s in samples.items()},
                             "rings":rings, "largest_absolute_change_all_sample_fields":changes}
        other = P["other_e"]
        all_cases[str(n)]["other_e_at_same_physical_r_1_2"] = [
            {"r":r, "B_for_positive_winding":other*P["v"]**2*samples[r*other*P["v"]]["B_over_signed_ev2"],
             "circumference":2*math.pi*samples[r*other*P["v"]]["dimensionless_radius_of_circle"]/(other*P["v"])}
            for r in (1,2)]
    diff_error = 2*(P["circumference_read_error"]+2*math.pi*P["proper_radius_error"])
    crossing = []
    for r in P["crossing_readout_radii"]:
        delta = (all_cases["2"]["samples"][str(r)]["proper_circumference"]
                 - all_cases["1"]["samples"][str(r)]["proper_circumference"])
        crossing.append({"r":r,"C_two_minus_C_one":delta,"read_interval":[delta-diff_error,delta+diff_error]})
    assert crossing[0]["read_interval"][0]>0 and crossing[1]["read_interval"][1]<0
    signed = {str(n): 2*math.pi*n/P["e"] for n in P["windings"]}
    return {"absolute_windings":all_cases,"signed_total_flux":signed,"circumference_crossover":crossing}


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=1e-8,abs_tol=1e-9)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=compute()
    dst=HERE/"results.json"
    if args.check:
        assert same(result,json.loads(dst.read_text(encoding="utf-8")))
        print("3441 OK: finite BPS profiles, stress integral, ring slopes and signed flux")
    else:
        dst.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
