"""Independent initial constraints check, spherical envelope and localized loads."""
import argparse
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def data(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def run():
    cfg = data(HERE.parent / "2854" / "inputs.json")
    doppler = cfg["doppler"]
    gamma = .5*(doppler + 1/doppler)
    speed = (doppler-1/doppler)/(doppler+1/doppler)
    dry = math.pi*cfg["target_radius_m"]**2 * cfg["target_length_m"]*cfg["target_density_kg_m3"]
    nheads = 2*cfg["instrument_copies_per_wall"]
    moving = nheads*dry*gamma
    compensation = moving*speed
    mass = 2*moving
    gc = 6.67430e-11/299792458**2
    def J(compactness):
        return 2*math.log(2/(1+math.sqrt(1-compactness)))
    S = math.exp(J(.33)/4 + J(.5)/2)
    less_tight_S = math.exp(.33/(8*(1-.33)**1.5) + .5/(4*(1-.5)**1.5))
    assert 1 < S < less_tight_S
    # Exact flat convolution with a ball majorizes every placement with bounded density.
    density = 2*cfg["target_density_kg_m3"]*gamma**2*S**6
    radius = (3*mass/(4*math.pi*density))**(1/3)
    eta = .5*gc*(2*math.pi*density*radius**2)
    assert math.isclose(eta,.75*gc*mass/radius,rel_tol=3e-15)
    guard = .01
    G_GeVminus2 = 6.71e-39
    W = math.pi*18*64*S**5*G_GeVminus2
    q = (1-1/S+eta)/(1-guard)**2 + 5*(1+guard)**4*W
    delta = eta/(1-q)
    assert q < 1 and eta+q*guard < guard
    Rc = cfg["hbar_c_eVm"]/1e-13
    weak_x = cfg["positions"]
    centres = [5-math.log(3)/2,5+math.log(3)/2]
    shell_edges = [x+side*.01 for x in centres for side in (-1,1)]
    gap_area = min(abs(t-s) for t in weak_x for s in shell_edges)*Rc
    gap_coord = (gap_area-2*cfg["tube_radial_halfwidth_m"])/S**2
    # For increasing areal r, d r / d s <= S^2. Extra two-sided 100 m buffer.
    far_eta = gc*mass/(2*gap_coord)
    far_delta = far_eta + q*delta
    geom_log_relative_length = 2*(-math.log1p(-delta))
    geom_log_relative_volume = 6*(-math.log1p(-delta))
    return {"head_mass_kg": dry, "number_of_heads": nheads, "gamma": gamma,
            "speed_c": speed, "relative_lorentz_factor_of_cospatial_counterstreams": 2*gamma**2-1,
            "all_heads_total_energy_equivalent_kg": moving,
            "DEC_min_counterenergy_GeV": compensation*cfg["kg_GeV"],
            "equal_and_opposite_counterenergy_GeV": moving*cfg["kg_GeV"],
            "S_exact_compactness_envelope_upper": S, "tangent_envelope_S_upper": less_tight_S,
            "projected_coordinate_density_upper_kg_m3": density, "rearranged_ball_radius_m": radius,
            "added_Newton_source_Linf": eta, "background_potential_piece_upper": W,
            "contraction_factor_upper": q, "conformal_ratio_deviation_upper": delta,
            "minimum_coordinate_gap_to_geometric_heads_m": gap_coord,
            "direct_added_conformal_source_at_heads_upper": far_eta,
            "conformal_ratio_deviation_at_heads_upper": far_delta,
            "fixed_points_length_log_deviation_upper": geom_log_relative_length,
            "fixed_material_domain_volume_log_deviation_upper": geom_log_relative_volume,
            "fixed_reference_volume_probability_deviation_upper": geom_log_relative_volume/4,
            "far_head_volume_probability_deviation_upper": -1.5*math.log1p(-far_delta)}


def close(a,b):
    return a.keys()==b.keys() and all(math.isclose(a[k],b[k],rel_tol=2e-12,abs_tol=1e-47) for k in a)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write",action="store_true")
    p.add_argument("--check",action="store_true")
    args = p.parse_args()
    report = run()
    stored = HERE/"independent_results.json"
    if args.write:
        stored.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    if args.check or not args.write:
        assert close(report,data(stored))
    print("2858 independent initial geometry audit passed")
