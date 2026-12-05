"""Track a paid conditional KG transition and an initial-stock control through one null sheet."""
import argparse
import hashlib
import json
import math
import runpy
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE / path).read_bytes())


def load(path):
    return runpy.run_path(str(HERE / path))


def same(left, right):
    np.testing.assert_allclose(left, right, atol=4e-11, rtol=0)


def birth_table(spec):
    gate = load(spec["heat_gate"])["compose"](read(spec["heat_setup"]))
    source = read(spec["source"])
    pa, pb = source["probability_excited_A"], source["probability_excited_B"]
    reg = np.array([-0.5j, math.sqrt(0.75)])
    probabilities = np.zeros((2, 2, 2))  # final page, initial B, final B
    for a, initial in np.ndindex(2, 2):
        weight = (pa if a else 1-pa)*(pb if initial else 1-pb)
        ket = gate @ np.kron(reg, np.eye(4)[:, 2*a+initial])
        # Y=1-ell; the returned page and final B act on separate outputs.
        local = (abs(ket)**2).reshape(2, 2, 2).sum(axis=1)[::-1]
        probabilities[:, initial, :] += weight*local
        same(local.sum(axis=0), ((abs(ket)**2).reshape(2,2,2)).sum(axis=(0,1)))
    same(probabilities.sum(axis=1), read(spec["face_page"])["heat_and_page"]["table_rows_Y0_Y1_columns_B0_B1"])
    return probabilities


def one_history(cfg, receiver, mass_low, gap, initial, final, emit, te):
    mass_before = mass_low+(initial+final)*gap
    energy = emit*gap/2
    x, d = cfg["emitter_position"], cfg["receiver_separation_from_emitter"]
    rows = []
    for side, name in [(-1,"left"),(1,"right")]:
        site = x+side*d
        velocity = side*energy/(receiver+energy)
        hit = (site-velocity*(te+d))/(1-velocity)
        assert te+d < x-d and hit > te+d
        rows.append((name,hit,receiver+(1-side)*energy))
    rows.append(("central",x,mass_before-2*energy))
    same(mass_before+2*receiver, rows[-1][2]+2*(receiver+energy))
    return rows


def compare(rows, blank, bounds, cfg, g):
    x0, x1 = bounds
    k = cfg["boost_normalization"]
    signed = [(lam,q) for _,lam,q in rows]+[(lam,-q) for _,lam,q in blank]
    integral = sum(q for lam,q in signed if x0 < lam < x1)
    boost = k*sum(lam*q for lam,q in signed if x0 < lam < x1)
    opt = 8*math.pi*g
    th0, th1 = [opt*sum(q for lam,q in signed if edge<lam) for edge in bounds]
    end = x1*th1-x0*th0
    screen = opt*sum(q*max(0,min(x1,lam)-x0) for lam,q in signed)
    same(screen,end+opt*boost/k)
    return np.array([integral,boost,end,screen])


def calculate(spec):
    p = birth_table(spec)
    page = p.sum(axis=(1,2))
    same(page,[71/112,41/112])
    same([p[:,0,1].sum(),p[:,1,0].sum()],[18/112,5/112])
    cfg = read(spec["clock_and_aperture"])
    gap = read(spec["KG"])["retuned"]["proper_gaps_a_b_KG"][1]
    receiver = read(spec["mass_receiver"])["receiver_rest_mass"]
    g = read(spec["linear_optics"])["new_static_fixture"]["geometry_length_per_KG_energy"]
    geom = load(spec["worldlines"])
    results = {}
    contrast = {}
    for name,te in [("original_time",spec["calibration_branch_emission_time"]),
                    ("held_out_time",spec["held_out_emission_time"])]:
        # Independent archived implementation of the one-high versus zero template.
        template_rows = geom["history"](cfg,gap/2,receiver,te)
        windows = {}
        for window,bounds in cfg["windows"].items():
            archived = geom["window"](template_rows,bounds,cfg["boost_normalization"],g,cfg["event_readout"])
            template = np.array([archived["delta_integrated_Tkk"],archived["delta_boost"],
                                 archived["lambda_expansion_boundary"],archived["area_first_order"]])
            averages = {}
            for reference in ("hold", "initial"):
                conditional = np.zeros((2,4))
                for y,ni,nf in np.ndindex(2,2,2):
                    pars = (cfg,receiver,spec["central_mass_at_both_low"],gap,ni,nf)
                    actual = one_history(*pars,nf,te)
                    ref = one_history(*pars,ni if reference=="initial" else 0,te)
                    diff = compare(actual,ref,bounds,cfg,g)
                    same(diff, (nf-(ni if reference=="initial" else 0))*template)
                    conditional[y] += p[y,ni,nf]/page[y]*diff
                averages[reference] = {"Y0":conditional[0].tolist(),"Y1":conditional[1].tolist(),
                    "page_difference":(conditional[1]-conditional[0]).tolist(),
                    "all_delivered":(page@conditional).tolist()}
            windows[window] = {"one_high_template":template.tolist(),**averages}
        results[name] = windows
        contrast[name] = {r:[windows[w][r]["page_difference"][1] for w in ("early","center","late","all")]
                          for r in ("hold","initial")}
    eta,eps = spec["family_error_probability"],spec["single_fraction_accuracy"]
    lowest = math.ceil(math.log(8/eta)/(2*eps**2))
    same(contrast["original_time"]["initial"][0],1483/2911*gap/2)
    same(contrast["original_time"]["hold"][0],559/2911*gap/2)
    for r in ("initial","hold"):
        h = contrast["held_out_time"][r]
        same(h[2]/h[0],9/11)
    return {"initial_B_final_B_probability_by_Y":p.tolist(),"delivered_page_probabilities":page.tolist(),
            "local_B_gap":gap,"photon_energy_if_emitted":gap/2,"capture": {
                "rest_mass_gain":math.sqrt(receiver**2+receiver*gap)-receiver,
                "kinetic_energy":receiver+gap/2-math.sqrt(receiver**2+receiver*gap)},
            "full_one_high_crossings_at_t0_vs_hold":geom["history"](
                dict(cfg,emitter_residual_mass=spec["central_mass_at_both_low"]),gap/2,receiver,0),
            "initial_stock_normalized_page_differences":[559/2911,1483/2911],
            "window_columns":["integrated_Tkk","boost","affine_endpoint_area_term","optical_area_change"],
            "boost_page_contrasts_early_center_late_all":contrast,"windows":results,
            "minimum_per_group_for_four_Bernoulli_fractions":lowest}


def clean(x):
    if isinstance(x,dict):
        return {k:clean(v) for k,v in x.items()}
    if isinstance(x,list):
        return [clean(v) for v in x]
    if isinstance(x,(float,np.floating)):
        return round(float(x),11) or 0.0
    return x


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    result = clean(calculate(read("inputs.json")))
    packed = (json.dumps(result,indent=2,ensure_ascii=False)+"\n").encode()
    if args.check:
        assert read("results.json")==result,"stored result differs"
    else:
        (HERE/"results.json").write_bytes(packed)
    print("1964",hashlib.sha256(packed).hexdigest()[:12],"paid gap",result["local_B_gap"])
