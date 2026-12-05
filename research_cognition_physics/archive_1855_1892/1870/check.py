"""Two real payments and five signed crossing populations, in one inertial frame."""
import argparse
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE / path).read_text(encoding="utf-8"))


def close(a, b):
    assert math.isclose(a, b, rel_tol=2e-13, abs_tol=1e-13), (a, b)


def history(config, payment, mass, emission):
    x = config["emitter_position"]
    d = config["receiver_separation_from_emitter"]
    kappa = config["boost_normalization"]
    residual = config["emitter_residual_mass"]
    assert emission + d < x - d
    tracks = []
    def add(name, time, energy, momentum, sign):
        q = energy - momentum
        tracks.append({"track": name, "lambda": time, "q": q, "sign": sign,
                       "signed_boost": sign * kappa * time * q})

    for side, name in [(-1, "left"), (1, "right")]:
        site = x + side * d
        t_abs = emission + d
        energy = mass + payment
        p = side * payment
        t_hit = (site - p / energy * t_abs) / (1 - p / energy)
        close(site + p / energy * (t_hit - t_abs), t_hit)
        add(name + "_paid", t_hit, energy, p, 1)
        add(name + "_baseline", site, mass, 0, -1)
        close(kappa * t_hit * (energy - p) - kappa * site * mass,
              kappa * payment * (x - side * emission))
    add("center_paid", x, residual, 0, 1)
    add("center_baseline", x, residual + 2*payment, 0, -1)
    return tracks


def window(tracks, bounds, kappa, g, error):
    lo, hi = bounds
    rows = [r for r in tracks if lo < r["lambda"] < hi]
    signed = lambda r: r["q"] * r["sign"]
    boost = sum(r["signed_boost"] for r in rows)
    area_factor = 8 * math.pi * g
    theta = lambda t: area_factor * sum(signed(r) for r in tracks if t < r["lambda"])
    area = area_factor * sum(signed(r) * max(0, min(hi, r["lambda"])-lo)
                             for r in tracks)
    boundary = hi * theta(hi) - lo * theta(lo)
    close(area, area_factor * boost / kappa + boundary)
    dl, dq = error["lambda_error"], error["null_momentum_error"]
    max_error = kappa * sum(r["q"]*dl + r["lambda"]*dq + dl*dq for r in rows)
    margin = min(min(abs(r["lambda"]-edge) for edge in bounds) for r in tracks)
    assert margin > dl
    return {"visible_tracks":[r["track"] for r in rows], "delta_integrated_Tkk":sum(map(signed,rows)),
            "delta_boost":boost, "clock_classification_margin":margin,
            "absolute_boost_error_budget":max_error + error["footprint_and_tail_boost_error_per_window"],
            "area_first_order":area, "lambda_expansion_boundary":boundary,
            "integrated_expansion_at_edges":[theta(lo),theta(hi)]}


def calculate():
    cfg = read("inputs.json")
    pay = read(cfg["source"])["source"]
    mat = read(cfg["depot_reference"])
    delta, mass = pay["single_X_energy"], read(cfg["mass_reference"])["receiver_rest_mass"]
    g = read(cfg["unit_reference"])["new_static_fixture"]["geometry_length_per_KG_energy"]
    kappa = cfg["boost_normalization"]
    sections = {}
    for name, emission in [("central",0),("delayed",cfg["delayed_emission"])]:
        rows = history(cfg,delta,mass,emission)
        w = {n:window(rows,limits,kappa,g,cfg["event_readout"])
             for n,limits in cfg["windows"].items()}
        left, right = w["early"]["delta_boost"], w["late"]["delta_boost"]
        coords = [(left+right)/(2*kappa*delta),(left-right)/(2*kappa*delta)]
        close(coords[0],cfg["emitter_position"])
        close(coords[1],emission)
        close(w["late"]["delta_integrated_Tkk"],0)
        close(w["all"]["delta_boost"],0)
        close(w["all"]["area_first_order"],0)
        max_coord_error = (w["early"]["absolute_boost_error_budget"]+
                           w["late"]["absolute_boost_error_budget"])/(2*kappa*delta)
        sections[name] = {"crossings":rows,"windows":w,"inferred_x_and_t":coords,
                          "coordinate_error_each":max_coord_error}
    central, late = sections["central"]["windows"], sections["delayed"]["windows"]
    for key in ["early","late"]:
        assert abs(central[key]["delta_boost"]-late[key]["delta_boost"]) > (
            central[key]["absolute_boost_error_budget"]+late[key]["absolute_boost_error_budget"])
    def mass_receipt(m):
        gain = 2*delta/(1+math.sqrt(1+2*delta/m))
        kinetic = delta*delta/(m+delta+math.sqrt(m*m+2*m*delta))
        close(gain+kinetic,delta)
        return {"initial_rest_mass":m,"final_rest_mass":m+gain,"rest_gain":gain,
                "kinetic_energy":kinetic,"speed":delta/(m+delta)}
    heavy = cfg["depot_receiver_total_initial_mass"]
    depot = mat["primary"]
    floor = mat["named_store"]["lower_energy_of_depot_plus_work_geo"]/g
    receipt = mass_receipt(heavy)
    min_energy = floor + depot["size"]*delta + receipt["kinetic_energy"]
    assert min_energy < heavy
    material_gap = depot["bath_mean_energy_gain"]+depot["W_energy_remaining"]
    assert abs(material_gap-delta) < 5.1e-11  # 1859 printed its gap to ten decimal places
    heavy_rows = history(cfg,delta,heavy,0)
    close(sum(r["signed_boost"] for r in heavy_rows if 6<r["lambda"]<8),delta)
    return {"materials":{"delta":delta,"two_qualified_given_ready_pair":pay["P_paid_X_per_four_four"]**2,
                         "two_qualified_given_independent_raw_pair":pay["P_paid_X_per_original_parent_trial"]**2},
            "mass_three":mass_receipt(mass),"histories":sections,
            "optics":{"G_per_KG":g,"registered_aperture":cfg["aperture_area"],
                      "late_fractional_area_difference":central["late"]["area_first_order"]/cfg["aperture_area"]},
            "large_receiver_test":{"mass_receipt":receipt,"conditional_minimum_allocated_rest_energy":min_energy,
                                   "remaining_rest_budget":heavy-min_energy,
                                   "supplemental_rest_energy_spent":material_gap-receipt["rest_gain"],
                                   "local_bath_gain_store":0,"local_bath_gain_exchange":depot["bath_mean_energy_gain"],
                                   "work_energy_remaining_exchange":depot["W_energy_remaining"]}}


def rounded(value):
    if isinstance(value, float):
        return 0.0 if abs(value)<1e-13 else float(format(value,".12g"))
    if isinstance(value,dict):
        return {k:rounded(v) for k,v in value.items()}
    if isinstance(value,list):
        return [rounded(v) for v in value]
    return value


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=rounded(calculate())
    output=HERE/"results.json"
    serialized=json.dumps(data,ensure_ascii=False,indent=2)+"\n"
    if args.check:
        assert data==read("results.json"), "stored results differ"
    else:
        output.write_text(serialized,encoding="utf-8")
    print("1870 verified",hashlib.sha256(serialized.encode()).hexdigest()[:12])
