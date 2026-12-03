"""Independent population-ratio and calibration audit; see the sources in the review."""
import hashlib
import json
import math
import sys
from pathlib import Path

OUT = Path(__file__).with_name("independent_results.json")

def run():
    # Three equal-shape translated windows, reversible contacts with equal throughputs.
    energy = (0.9, 1.7, 1.9)
    population = (1, 0.5, 0.4)
    edges = [(0, 1), (1, 2), (0, 2)]
    ratios = [population[j]/population[i] for i, j in edges]
    beta = [-math.log(r)/(energy[j]-energy[i]) for r, (i,j) in zip(ratios, edges)]
    assert math.isclose(ratios[0]*ratios[1], ratios[2])
    assert abs(beta[1]-beta[0]) > 0.2
    # Paper's printed Table 4 for the 143 cm^-1 mode. First temperature alone fixes gain.
    c2 = 1.438776877  # hc/k_B in kelvin centimetres
    cal, holds = 283, (298, 323)
    rows = {
        "514.5": ((0.487,0.021), (0.505,0.019), (0.543,0.019)),
        "647.1": ((0.582,0.012), (0.605,0.013), (0.624,0.015)),
    }
    checks = {}
    for wavelength, ((r0,s0), *others) in rows.items():
        tests = []
        for temp, (obs, sigma) in zip(holds, others):
            scale = math.exp(c2*143*(1/cal-1/temp))
            pred = scale*r0
            # Conservative comparison of reported margins; no assertion of independence.
            margin = scale*s0+sigma
            tests.append(dict(T=temp, predicted=round(pred,7), observed=obs,
                              residual=round(obs-pred,7), sum_reported_margins=round(margin,7)))
            assert abs(obs-pred) < margin
        checks[wavelength] = tests
    return dict(ratios=ratios, beta_per_J=[round(x,8) for x in beta], anatase_checks=checks)

if __name__ == "__main__":
    data = run()
    if "--check" in sys.argv:
        assert json.loads(OUT.read_bytes()) == data
    else:
        with OUT.open("x",encoding="utf-8") as out:
            json.dump(data,out,indent=2,ensure_ascii=False)
            out.write("\n")
    print("2097 independent gain and transitivity",hashlib.sha256(OUT.read_bytes()).hexdigest()[:12])
