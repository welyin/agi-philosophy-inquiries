"""Exclusive charmonium rates: real overlap, exact uncertainty boxes and a calibration countermodel."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def overlap(x, y, z):
    return (x+y-z)/(2*math.sqrt(x*y))


def envelope(rates, width, k):
    # Bounds from the two z faces; no stationary interior for fixed positive z.
    xl, yl, zl = rates-k*width
    xh, yh, zh = rates+k*width
    assert min(xl, yl, zl) > 0
    vals = []
    for z in [zl, zh]:
        pairs = list(itertools.product([xl,xh],[yl,yh]))
        pairs += [(y-z,y) for y in (yl,yh) if xl <= y-z <= xh]
        pairs += [(x,x-z) for x in (xl,xh) if yl <= x-z <= yh]
        vals.extend(overlap(x,y,z) for x,y in pairs)
    return max(-1.,min(vals)), min(1.,max(vals))


def first_contact(f, upper):
    lo, hi = 0., upper
    assert f(lo)>0 and f(hi)<0
    for _ in range(52):
        mid = (lo+hi)/2
        if f(mid)>0:
            lo = mid
        else:
            hi = mid
    return (lo+hi)/2


def calculate():
    cfg = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
    rows, widths, output = [], [], {}
    for key in ["jpsi","psi2s"]:
        data = np.asarray(cfg[key]["branching_stat_syst"])
        corrected = data * np.array([1,cfg[key]["p_wave_factor"],1])[:,None]
        x,y,z = rates = corrected[:,0]
        k = overlap(x,y,z)
        # Two inequivalent microscopic overlap assignments with identical inclusive rates:
        # a shared single output with a phase, or two unresolved orthogonal records.
        v = np.array([math.sqrt(x),0])
        w_coherent = math.sqrt(y)*np.array([np.exp(1j*math.acos(k)),0])
        w_record = math.sqrt(y)*np.array([k,math.sqrt(1-k*k)])
        for w in [w_coherent,w_record]:
            assert np.isclose(np.linalg.norm(v-w)**2, z)
        rows.append(rates)
        widths.append(corrected[:,1:].sum(axis=1))
        output[key] = {"in_phase_overlap": round(k,10), "pure_model_angle_deg": round(math.degrees(math.acos(k)),6),
                       "overlap_interval_one_marginal_width": np.round(envelope(rates,widths[-1],1),10).tolist()}
    j, excited = rows
    predicted = excited[0]+excited[1]-2*math.sqrt(excited[0]*excited[1])*overlap(*j)
    crossing = first_contact(lambda k:envelope(j,widths[0],k)[0]-envelope(excited,widths[1],k)[1], 1.8)
    def displaced(row, fraction):
        x,y,z = row
        s = math.sqrt(x)+fraction*math.sqrt(y)
        assert s>0 and s*s-y+z>0
        return overlap(s*s,y,z)
    threshold = first_contact(lambda e:displaced(j,-e)-displaced(excited,e), .6)
    common = displaced(j,-threshold)
    # The joint threshold can be achieved with neutral-channel contaminants collinear with each S.
    for row, signed in [(j,-threshold),(excited,threshold)]:
        x,y,z = row
        true_s = math.sqrt(x)+signed*math.sqrt(y)
        assert np.isclose((true_s-signed*math.sqrt(y))**2,x)
        assert np.isclose(true_s**2+y-2*true_s*math.sqrt(y)*common,z)
    output.update({"held_out_charged_psi2s_in_1e_minus6":round(predicted,10),
                   "common_overlap_first_box_multiplier": round(crossing,10),
                   "minimum_neutral_amplitude_error_relative_to_charged_em_at_central_data":round(threshold,10),
                   "common_overlap_at_amplitude_threshold":round(common,10)})
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = calculate()
    out = json.dumps(result, indent=2) + "\n"
    path = HERE/"results.json"
    if args.check:
        assert json.loads(path.read_text(encoding="utf8"))==result
    else:
        path.write_text(out, encoding="utf8")
    print("1933 main", hashlib.sha256(out.encode()).hexdigest()[:12])
