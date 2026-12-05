"""Proton-decay exclusion after optimizing an independent all-left scalar coefficient."""
from argparse import ArgumentParser
import json
from math import pi, sqrt, isclose
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE / path).read_text(encoding="utf-8"))


def limits(row, n):
    spread = n * sum(row[1:])
    return row[0] - spread, row[0] + spread


def run():
    cfg = read("inputs.json")
    old = read(cfg["old_thresholds"])
    flavor = old["marked_single_X_electron"][cfg["flavor_label"]]
    branch = flavor["cases"]["split_at_1e13"]
    spectrum, = [value["ALPHA"]["at_lower_end"] for value in old.values()
                 if isinstance(value, dict) and "ALPHA" in value]
    r1 = spectrum["r1"]
    u = spectrum["poles_GeV"]["U"]
    fL, fR = flavor["electron_duql_and_qque_modulus"]
    Gx = (r1["gX"] / u) ** 2
    cL, cR = Gx * r1["duql_A"] * fL, Gx * r1["qque_A"] * fR
    mp, mpi, me = cfg["proton_neutral_pion_electron_GeV"]
    mass_box = cfg["absolute_mass_sensitivity_box_GeV"]
    unit = cfg["search_lower_year"] * cfg["year_s"] / cfg["hbar_GeV_s"]
    mixed0, mixed1 = cfg["mixed_W0_W1_abs_with_component_errors_GeV2"]
    same0, same1 = cfg["all_left_W0_W1_abs_with_component_errors_GeV2"]
    floors = {}
    for n in [0, 1, 2]:
        dm = mass_box if n else 0.
        # E=mP/2+(me^2-mpi^2)/(2*mP) in the complete rectangular mass box.
        p0, e0 = mp-dm, me-dm
        emin = (p0*p0 + e0*e0 - (mpi+dm)**2) / (2*p0)
        pmin = sqrt(emin**2-(me+dm)**2)
        rho, mu = (me+dm)/emin, (me+dm)/p0
        K = unit * emin*pmin/(16*pi*(mp+dm))
        mlo, mhi = limits(mixed0,n)
        m1hi = limits(mixed1,n)[1]
        slo = limits(same0,n)[0]
        assert slo > 0 and mlo > 0
        tilt = mu * limits(same1,n)[1] / slo
        # Independent strong phases/parity conventions bounded by absolute values.
        rem = cR*mlo - cL*mu*m1hi - tilt*(cL*mhi + cR*mu*m1hi)
        floor = K*(1-rho)*max(0., rem)**2/(1+tilt**2)
        floors[str(n)] = dict(max_scalar_tilt=tilt, minimum_rate_over_search=floor,
                              upper_partial_lifetime_year=cfg["search_lower_year"]/floor)
    assert floors["0"]["minimum_rate_over_search"] > 370
    assert floors["1"]["minimum_rate_over_search"] > 140
    assert floors["2"]["minimum_rate_over_search"] > 20
    ene = (mp**2 + me**2 - mpi**2)/(2*mp)
    kin = unit*ene*sqrt(ene**2-me**2)/(16*pi*mp)
    scalar = sqrt(kin*(1+me/ene)*(same0[0]**2 + (me/mp*same1[0])**2))
    rhi = branch["comparison_rate_sandwich"][1]
    # Directed outward padding for the stored (10-significant-digit) upper endpoint.
    rhi += 1.e-8
    radius = (1-sqrt(rhi))/scalar
    c = radius*cfg["small_scalar_fraction_of_guaranteed_radius"]
    mass = u*branch["comparison_r"]
    y = sqrt(c*mass**2/cfg["illustrative_scalar_matching_gain_at_2GeV"])
    la, lc = cfg["illustrative_two_local_overlap_magnitudes_GeV"]
    assert la == lc
    h = y*la
    old_gate = read(cfg["old_transfer"])
    gate_cfg = read(cfg["old_transfer_inputs"])
    n = gate_cfg["half_cycles"]
    duration = pi*sqrt(2*n-1)/(sqrt(2)*h)
    assert isclose(duration*h, old_gate["full_time"]*gate_cfg["h"], rel_tol=1.e-10)
    assert 0 < radius and (sqrt(rhi)+c*scalar)**2 < 1
    width_lower = y**2*mass/(16*pi)
    port_upper = min(1.,(2*sqrt(2)*h*h*duration/width_lower)**2)
    small_y=cfg["small_matched_yukawa"]
    small_c=cfg["illustrative_scalar_matching_gain_at_2GeV"]*small_y**2/mass**2
    small_T=duration*h/(small_y*la)
    width_upper=cfg["total_open_width_upper_in_single_channel_units"]*small_y**2*mass/(16*pi)
    added_error=gate_cfg["slots"]*width_upper*small_T
    assert port_upper < 1.e-20 and small_c < radius and added_error < 3.e-5
    return dict(gauge_Wilsons_magnitudes_at_2GeV=[cL,cR],
                r1_chirality_floors=floors,
                r6p5_central=dict(original_gauge_upper=rhi,
                                  guaranteed_scalar_radius_GeV_minus2=radius,
                                  chosen_abs_coefficient_GeV_minus2=c,
                                  total_upper_over_search=(sqrt(rhi)+c*scalar)**2,
                                  scalar_mass_GeV=mass, equal_yukawa_magnitude=y,
                                  balanced_local_matrix_element_GeV=h,
                                  old_gate_full_duration_s=duration*cfg["hbar_GeV_s"],
                                  open_single_channel_width_lower_GeV=width_lower,
                                  open_single_slot_delivery_probability_upper=port_upper,
                                  small_coupling_open_example=dict(
                                      scalar_abs_C_GeV_minus2=small_c,
                                      full_time_s=small_T*cfg["hbar_GeV_s"],
                                      total_loss_generator_bound_GeV=width_upper,
                                      four_port_additional_half_diamond_error=added_error),
                                  minimum_time_at_guaranteed_disk_edge_s=duration
                                  *sqrt(c/radius)*cfg["hbar_GeV_s"]))


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--write",action="store_true")
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    out=run()
    target=HERE/"results.json"
    if args.write:
        with target.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(out, indent=2)+"\n")
    if args.check or not args.write:
        assert json.loads(target.read_text(encoding="utf-8")) == out
    print(json.dumps(out,indent=2))
