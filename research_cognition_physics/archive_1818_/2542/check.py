"""Finite-bin antineutrino scattering and a second-energy holdout."""
import argparse
import hashlib
import json
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent


def integrate(low, high, mu, L, R, C):
    return R*(high-low) + L*((1-low)**3-(1-high)**3)/3 - mu*C*(high**2-low**2)/2


def invert_three(fractions, edges, mu):
    a = edges[0]
    w = edges[1]-a
    if not all(h-l == w for l,h in zip(edges, edges[1:])):
        raise ValueError("Three equally wide calibration bins required")
    m0, m1, m2 = [p/w for p in fractions]
    L = (m2-2*m1+m0)/(2*w*w)
    b = (m1-m0-2*L*w*w)/w
    c = m0 - b*w/2 - L*w*w/3
    slope = b-2*L*a
    intercept = c - slope*a - L*a*a
    return L, intercept-L, -(slope+2*L)/mu


def predicted_edge_windows(energy, step, L, R, C):
    mu = 1/energy
    edge = 2/(2+mu)
    last = integrate(edge-step, edge, mu, L, R, C)
    penult = integrate(edge-2*step, edge-step, mu, L, R, C)
    return last, penult


def ratio_bounds(emin, emax, step, L, R, C):
    xlo, xhi = 1/(1+2*emax), 1/(1+2*emin)
    def intercept(x):
        return R+L*x*x-2*C*x
    candidates = [intercept(x) for x in (xlo, xhi)]
    if xlo <= C/L <= xhi:
        candidates.append(intercept(C/L))
    offsets = min(candidates), max(candidates)
    slopes = 2*L*xlo+C/emax, 2*L*xhi+C/emin
    assert C >= 0 and min(slopes) > 0
    vals = [(f+b*step/2+L*step**2/3)/(f+3*b*step/2+7*L*step**2/3)
            for f in offsets for b in slopes]
    return min(vals), max(vals)


def dec(v):
    return round(float(v),11)


def calculate(data):
    left = F(data["example_left"])
    right = F(data["example_right"])
    L, R, C = left*left, right*right, left*right
    ecal = F(data["calibration_energy_over_mass"])
    edges = list(map(F, data["calibration_edges_y"]))
    mass = F(data["mass_MeV"])
    rates = [integrate(low,high,1/ecal,L,R,C) for low,high in zip(edges,edges[1:])]
    fractions = [v/sum(rates) for v in rates]
    ell, rr, cc = invert_three(fractions, edges, 1/ecal)
    assert (rr/ell, cc/ell) == (R/L,C/L)
    assert ell*rr == cc**2
    estar = (ell/cc-1)/2
    step = F(data["holdout_window_width_y"])
    uncertainty = F(data["holdout_energy_relative_uncertainty"])
    scenarios = {}
    intervals = {}
    for lab, inter in [("coherent",C),("paths_separately_recorded",F(0)),("mirrored_relative_sign",-C)]:
        last, prev = predicted_edge_windows(estar, step, L, R, inter)
        scenarios[lab] = {"last_over_preceding":dec(last/prev),"exact_ratio":str(last/prev),
                          "probability_last_given_either":dec(last/(last+prev))}
        if inter >= 0:
            lo,hi = ratio_bounds(estar*(1-uncertainty),estar*(1+uncertainty),step,L,R,inter)
            intervals[lab] = [lo,hi]
            for i in range(101):
                en = estar*(1-uncertainty+2*uncertainty*i/100)
                a,b = predicted_edge_windows(en,step,L,R,inter)
                assert lo <= a/b <= hi
    assert scenarios["coherent"]["exact_ratio"] == "7/22"
    lo = intervals["paths_separately_recorded"][0]
    hi = intervals["coherent"][1]
    data_obs = data["MUNU_one_bar"]
    assert data_obs["forward"] - data_obs["normalized_background"] == data_obs["source_reported_difference"]
    return {"round":2542,"calibration_fractions_exact":[str(z) for z in fractions],
            "calibration_fractions":[dec(z) for z in fractions],
            "example_calibration_recoil_keV":[dec(1000*mass*ecal*a) for a in edges],
            "shape_inferred_R_over_L_C_over_L":[str(rr/ell),str(cc/ell)],
            "predicted_holdout_energy_over_mass":str(estar),
            "example_holdout_recoil_edges_keV":[dec(1000*mass*estar*(2/(2+1/estar)-k*step)) for k in (2,1,0)],
            "three_holdout_predictions":scenarios,
            "arbitrary_spectrum_over_five_percent_energy_window_ratio_bounds":{key:list(map(dec,v)) for key,v in intervals.items()},
            "symmetric_conditional_last_bin_probability_error_budget":dec((lo/(1+lo)-hi/(1+hi))/2),
            "MUNU_printed_one_bar_background_subtracted_rate_per_live_day":[dec(F(15)/F("5.3")),dec(F(12)/F("5.3"))]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    result = calculate(json.loads((HERE/"inputs.json").read_text(encoding="utf-8-sig")))
    encoded = (json.dumps(result,ensure_ascii=False,indent=2)+"\n").encode()
    out = HERE/"results.json"
    if args.check:
        if json.loads(out.read_text(encoding="utf-8-sig")) != result:
            raise SystemExit("2542 results mismatch")
    else:
        out.write_bytes(encoded)
    print("2542",hashlib.sha256(encoded).hexdigest()[:12])
