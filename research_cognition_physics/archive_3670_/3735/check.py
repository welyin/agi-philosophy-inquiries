"""Conditional information and best-case same-neutrino reuse in two SNO-sized targets."""
import argparse
from bisect import bisect_right
import json
from math import expm1, isclose, pi
from pathlib import Path
import numpy as np

HOME = Path(__file__).resolve().parent


def read(name):
    return json.loads((HOME / name).read_text(encoding="utf8"))


def interp(e, points):
    x, y = points
    if e <= x[0]:
        return y[0]
    if e >= x[-1]:
        return y[-1]
    i = bisect_right(x, e) - 1
    t = (e - x[i]) / (x[i+1] - x[i])
    return y[i] + t * (y[i+1] - y[i])


def integrate(f, knots, lo, hi):
    x = sorted({lo, hi, *(v for v in knots if lo < v < hi)})
    return sum((b-a)*(f(a) + 4*f((a+b)/2) + f(b))/6 for a,b in zip(x,x[1:]))


def quantum_branch():
    # Equal kinematics. The physical register K starts unbiased in both models.
    i, z = np.eye(2), np.diag([1., -1.])
    bell = np.array([1., 0., 0., 1.])/np.sqrt(2)
    rho = np.outer(bell, bell)
    rz = np.kron(i, z)
    x = np.array([[0., 1.],[1., 0.]])
    out = {}
    for name,state in (("preserving",rho),("hidden_phase",(rho + rz @ rho @ rz)/2)):
        partial_transpose = state.reshape(2,2,2,2).transpose(0,3,2,1).reshape(4,4)
        eigenvalues = np.linalg.eigvalsh(partial_transpose)
        out[name] = {"negativity":float(-sum(eigenvalues[eigenvalues<0])),
                     "XX":float(np.trace(state @ np.kron(x,x))),
                     "tagged_Bell_fidelity":float(bell @ state @ bell),
                     "trace":float(np.trace(state))}
    return out


def compute():
    cfg = read("inputs.json")
    base, data = read(cfg["nc_table_from"]), read(cfg["spectrum_and_mass_from"])
    spec = data["spectrum_energy_MeV_0p1_steps"]
    density = ([i/10 for i in range(len(spec)+1)], [0.] + spec)
    nc = list(zip(*([(0.,0.),(base["threshold_MeV"],0.)] + base["NC_cm2"])))
    cc = list(zip(*([(0.,0.),(cfg["second_CC_threshold_MeV"],0.)] + cfg["electron_CC_cm2"])))
    lo,hi=cfg["source_energy_domain_MeV"]
    loss=cfg["deuteron_breakup_MeV"]
    primary_knots=list(density[0])+list(nc[0])
    def weight(e):
        return interp(e,density)*interp(e,nc)
    norm=integrate(weight,primary_knots,lo,hi)
    efficiency=cfg["first_capture_efficiency"]
    # Among taggers of fixed mean efficiency, retaining the upper energy tail
    # maximizes a monotone second-hit probability (bathtub principle).
    lower,upper=lo,hi
    for _ in range(65):
        trial=(lower+upper)/2
        if integrate(weight,primary_knots,trial,hi)>efficiency*norm:
            lower=trial
        else:
            upper=trial
    cut=(lower+upper)/2
    rad=cfg["heavy_water_radius_cm"]
    nd=2 * data["heavy_water_tonnes"]*1e6*data["N_A"] / data["molar_mass_g"]
    column=nd / (4*pi*rad**3/3) * 2*rad
    by_channel={}
    for name,channel in (("NC",nc),("electron_CC",cc)):
        assert all(b>=a for a,b in zip(channel[1],channel[1][1:]))
        grid=primary_knots+[e+loss for e in channel[0]]
        def times_bound(e):
            return weight(e)*column*interp(max(0.,e-loss),channel)
        full_bound=integrate(times_bound,grid,lo,hi)/norm
        selected_bound=integrate(times_bound,grid,cut,hi)/(efficiency*norm)
        max_optical_depth=column*interp(hi-loss,channel)
        unconditional_bound=-expm1(-max_optical_depth)
        assert full_bound <= selected_bound <= unconditional_bound * (1+1e-12)
        observed=cfg["first_salt_signal_center"]
        by_channel[name]={"pointwise_second_hit_upper":unconditional_bound,
                         "mean_if_first_tag_uniform_upper":full_bound,
                         "mean_with_any_first_tag_of_fixed_mean_upper":selected_bound,
                         "second_hits_per_2010_first_tags_upper":selected_bound*observed,
                         "second_hits_in_all_primary_interactions_at_inferred_exposure_upper":full_bound*observed/efficiency,
                         "minimum_first_tags_for_mean_one_under_best_selection":1/selected_bound}
    assert isclose(integrate(weight,primary_knots,cut,hi)/norm,efficiency,rel_tol=1e-12)
    return {"first_tag_upper_tail_cut_MeV":cut,"diametral_column_deuterons_cm2":column,
            "max_outgoing_energy_MeV":hi-loss,"second_target":by_channel,"quantum_branch":quantum_branch()}


def check(actual,stored):
    if isinstance(actual,dict):
        assert actual.keys()==stored.keys()
        for key in actual:
            check(actual[key],stored[key])
    else:
        assert isclose(actual,stored,rel_tol=2e-11,abs_tol=1e-30),(actual,stored)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    out=compute()
    if parser.parse_args().check:
        check(out,read("results.json"))
        print("3735 Bell-partner witness and two-interaction column bounds verified")
    else:
        print(json.dumps(out,indent=2))
