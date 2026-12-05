"""Recompute the two ion codes using only the published summaries, not digitized points."""
import argparse
import cmath
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))


def omega(theta):
    return cmath.exp(1j * theta)


def state(sample, complement_contrast):
    """One physical 2-qubit competitor. All single-excitation labels are energy ordered."""
    a, b = sample["target_basis"]
    u, v = sorted(set(range(4)) - {a, b})
    first, second = sample["population"]
    left = 1 - first - second
    rho = [[0j for _ in range(4)] for _ in range(4)]
    rho[a][a], rho[b][b] = first, second
    rho[u][u] = rho[v][v] = left / 2
    rho[a][b] = rho[b][a] = sample["contrast"] / 2
    rho[u][v] = 1j * complement_contrast / 2
    rho[v][u] = rho[u][v].conjugate()
    for i, j in [(a, b), (u, v)]:
        assert (rho[i][i] * rho[j][j]).real + 1e-14 >= abs(rho[i][j]) ** 2
    return rho


def parity(rho, angle_a, angle_m):
    # X(phi)|0> = exp(i phi)|1>, X(phi)|1> = exp(-i phi)|0>
    return sum(rho[i][3-i] * omega((1-2*(i//2))*angle_a + (1-2*(i%2))*angle_m)
               for i in range(4)).real


def scan(rho, direction):
    points = CFG["prospective"]["full_uniform_phase_points"]
    angles = [2 * math.pi * i / points for i in range(points)]
    curve = [parity(rho, t, direction*t) for t in angles]
    amplitude = 2 * abs(sum(x * omega(-2*t) for x, t in zip(curve, angles))) / points
    return curve, amplitude


def chsh(axes):
    x, y = sorted(map(abs, axes), reverse=True)[:2]
    return 2 * math.hypot(x, y)


def ideal_routes(high):
    """Real pulse areas on a heralded column; display phases in calibrated frames."""
    # Basis (atom, molecule, n). Both subsequent carriers leave n unchanged.
    psi = {("S","u",0):2**-.5, ("S","v",1):2**-.5}
    def carrier(x, y, vec):
        mapping = {x:y, y:x}
        return {(a,mapping.get(m,m),n):v for (a,m,n),v in vec.items()}
    if high:
        psi = carrier("u","w",psi)
        psi = carrier("u","v",psi)
    out = {}
    for (atom, molecule, n), value in psi.items():
        if atom == "S" and n == 1:
            atom, n = "D", 0
        out[(atom,molecule,n)] = value
    expected = {("S","w",0),("D","u",0)} if high else {("S","u",0),("D","v",0)}
    assert set(out) == expected and abs(sum(v*v for v in out.values())-1) < 1e-12
    return {" ".join(map(str,key)):round(value**2,12) for key,value in out.items()}


def summary(sample):
    p, q = sample["population"]
    dp, dq = sample["population_width"]
    c, dc = sample["contrast"], sample["contrast_width"]
    total, remainder = p+q, 1-p-q
    wanted = sample["original_phase_direction"]
    rho0, rho1 = state(sample, 0), state(sample, remainder)
    curve0, measured0 = scan(rho0, wanted)
    curve1, measured1 = scan(rho1, wanted)
    assert max(abs(x-y) for x,y in zip(curve0, curve1)) < 1e-12
    assert max(abs(measured0-c), abs(measured1-c)) < 1e-12
    assert scan(rho0, -wanted)[1] < 1e-12
    assert abs(scan(rho1, -wanted)[1]-remainder) < 1e-12
    f = (total + c) / 2
    assert abs(f - sample["fidelity_printed"][0]) < .0051
    gamma = c / (2*math.sqrt(p*q))
    hidden_trace = math.sqrt(1-gamma**2)
    normalized_guess = (1 + math.sqrt(1-(c/total)**2)) / 2
    low_z = max(0.0, 2*(total-dp-dq)-1)
    return {
        "published_sums": {"phase_trials":sum(sample["phase_trials"]),
            "population_trials":sample["population_trials"],
            "target_population":total, "fidelity_from_printed_components":f},
        "opposite_scan_max":remainder,
        "one_marginal_width_box_opposite_scan_max":remainder+dp+dq,
        "least_maximal_CHSH":chsh([c,c,2*total-1]),
        "one_marginal_width_box_CHSH_floor":chsh([c-dc,c-dc,low_z]),
        "specific_same_original_curve_competitor_CHSH":chsh([c+remainder,c-remainder,2*total-1]),
        "conditional_hidden_system": {"root_fidelity_floor":gamma,
            "equal_prior_trace_distance_ceiling":hidden_trace,
            "actual_prior_optimal_correct_guess_ceiling":normalized_guess},
        "motion_to_atom_if_independent_prep_and_read_certificate":
            {"example_choi_floor":f-CFG["prospective"]["max_attributed_prep_plus_final_readout_trace_error_example"]}}


def rounded(x):
    if isinstance(x, dict):
        return {k:rounded(v) for k,v in x.items()}
    return round(x, 12) if isinstance(x, float) else x


def compute():
    m = CFG["material"]
    out = {k:summary(v) for k,v in CFG["samples"].items()}
    out["ideal_pulse_route_probabilities"] = {
        "low":ideal_routes(False), "high":ideal_routes(True)}
    assert out["low"]["one_marginal_width_box_CHSH_floor"] > 2
    assert out["high"]["least_maximal_CHSH"] < 2 < out["high"]["specific_same_original_curve_competitor_CHSH"]
    out["frequency_checks"] = {
        "rounded_comb_estimate_GHz":abs(m["comb_tooth_difference"]*m["approx_rep_Hz"]-2*m["approx_AOM_Hz"])/1e9,
        "bus_quantum_in_zeptojoules":m["planck_J_s"]*m["axial_opposed_mode_Hz"]/1e-21,
        "signed_internal_energy_difference_THz_D_branch_minus_S_branch":{
            "low":(m["atom_gap_Hz"]-CFG["samples"]["low"]["molecular_gap_Hz"])/1e12,
            "high":(m["atom_gap_Hz"]+CFG["samples"]["high"]["molecular_gap_Hz"])/1e12}}
    return rounded(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    encoded = json.dumps(compute(), sort_keys=True, indent=2) + "\n"
    path = HERE / "results.json"
    if args.check:
        assert path.read_text(encoding="utf-8") == encoded
    else:
        path.write_text(encoded, encoding="utf-8")
    print("2202 Ca+-CaH+ parity and motional record PASS", hashlib.sha256(encoded.encode()).hexdigest()[:12])
