"""Thermal and coherent tests of the projected, finite P-C-B reaction."""
import argparse
import hashlib
import json
from math import factorial, pi
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_bytes())
SOURCE = json.loads((HERE / CFG["material"]).read_bytes())


def clean(x):
    return float(f"{x:.10g}") if abs(x) > 1e-12 else 0.0


def material():
    m = SOURCE["periodic_cells"]
    e = SOURCE["onsite_parent_contact_and_link_pair"]
    g = SOURCE["onsite_birth_g"]
    a, b = SOURCE["assisted_single_material_hops"]
    h = np.diag(np.tile(e, m))
    for x in range(m):
        p = 3*x
        for i, j, hop in ((p, p+1, g), (p+1, p+2, a), (p+2, (p+4) % (3*m), b)):
            h[i,j] = h[j,i] = hop
    return h


def bridge(distance, dimension):
    # A phase-corrected resonant swap on each old edge, then a balanced end read.
    path = [0,1]
    for x in range(distance):
        path.extend([3*x+2, 3*x+4])
    path.append(3*distance)
    order = np.eye(dimension)
    for k in range(len(path)-1, 1, -1):
        order[[path[k],path[k-1]]] = order[[path[k-1],path[k]]]
    mixer = np.eye(dimension)
    mixer[:2,:2] = np.array([[1,1],[1,-1]]) / np.sqrt(2)
    return order.T @ mixer @ order


def page_contrast(density):
    return float((2*density[0,1]/(density[0,0]+density[1,1])).real)


def inspect_temp(beta, h, levels, eigenvectors):
    full = (eigenvectors*np.exp(-beta*levels)) @ eigenvectors.T
    full /= np.trace(full)
    parent = full[::3,::3]
    p = np.trace(parent)
    rho = parent / p
    m = len(rho)
    coeff = [1.]
    for d in range(1, m//2 + 1):
        u = bridge(d, len(h))
        detected = np.diag(u @ full @ u.T)
        v = (detected[0]-detected[3*d])/(detected[0]+detected[3*d])
        assert abs(detected[0]+detected[3*d]-2*p/m) < 1e-13
        assert abs(v-m*rho[0,d]) < 1e-13
        coeff.append(v)
    reconstructed = np.array([[coeff[min((x-y)%m,(y-x)%m)]/m for x in range(m)] for y in range(m)])
    assert np.allclose(rho, reconstructed, atol=1e-13, rtol=0)
    return rho, {"parent_probability": clean(p), "local_two_address_probability":clean(2*p/m),
                 "positive_port_probability_all_thermal_trials":clean(p*(1+coeff[1])/m),
                 "positive_port_given_in_two_addresses":clean((1+coeff[1])/2),
                 "real_bridge_contrasts_by_distance":list(map(clean, coeff[1:]))}


def evaluate():
    h = material()
    m = SOURCE["periodic_cells"]
    levels, u = np.linalg.eigh(h)
    g = SOURCE["onsite_birth_g"]
    a, b = SOURCE["assisted_single_material_hops"]
    for k in range(5):
        assert np.isclose(np.linalg.matrix_power(h,k)[0,3], g*g*a*b if k == 4 else 0)
    beta = CFG["training_beta_J0"]
    rho1, info1 = inspect_temp(beta, h, levels, u)
    b2 = CFG["held_out_beta_J0"]
    assert b2 == 2*beta
    rho2, info2 = inspect_temp(b2, h, levels, u)
    square = rho1@rho1
    square /= np.trace(square)
    fixed_v = page_contrast(square)
    actual_v = info2["real_bridge_contrasts_by_distance"][0]
    assert actual_v-fixed_v > .02
    # Independent computation using the three-dimensional momentum blocks.
    modes = 2*pi*np.arange(m)/m
    bloch = []
    for k in modes:
        ez = np.array(SOURCE["onsite_parent_contact_and_link_pair"])
        hk = np.diag(ez)
        hk[0,1] = hk[1,0] = g
        hk[1,2] = hk[2,1] = abs(a+b*np.exp(1j*k))
        energies, vectors = np.linalg.eigh(hk)
        bloch.append((energies,vectors[0]**2))
    for inv_temp, rho in ((beta,rho1),(b2,rho2)):
        gw = np.array([w@np.exp(-inv_temp*es) for es,w in bloch])
        assert np.max(abs(np.sort(gw/sum(gw))-np.linalg.eigvalsh(rho))) < 1e-12

    def moving(t):
        # Start at the actual P0 with a thermally independent empty route.
        packet = u @ (u[0]*np.exp(-1j*t*levels))
        p = float(sum(abs(packet[::3])**2))
        outside = float(sum(abs(packet[3::3])**2))
        return {"all_parent":clean(p), "named_neighbour_parent":clean(abs(packet[3])**2),
                "outside_source_parent_unconditional":clean(outside), "outside_given_parent":clean(outside/p)}
    t = CFG["early_time_in_hbar_over_J0"]
    n = CFG["integer_time_multiple"]
    short,long = moving(t),moving(n*t)
    bound = n*n*short["outside_given_parent"]
    se,le = CFG["early_late_probability_error_budgets"]
    slack = long["outside_given_parent"]-le-bound-n*n*se
    assert slack > .04
    return {"dimension_per_original_sign":len(h),
            "four_move_coefficient_in_J0_units":clean(g*g*a*b/factorial(4)),
            "training":info1,"held_out":info2,
            "one_fixed_parent_H_predicted_held_out_contrast":clean(fixed_v),
            "difference_in_held_out_contrast":clean(actual_v-fixed_v),
            "half_trace_distance_from_squaring":clean(sum(abs(np.linalg.eigvalsh(rho2-square)))/2),
            "early":short,"late":long,"one_fixed_parent_H_max_late_loss":clean(bound),
            "positive_margin_after_registered_error_budgets":clean(slack)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    checking = parser.parse_args().check
    raw = (json.dumps(evaluate(),indent=2)+"\n").encode()
    dest = HERE/"results.json"
    if checking:
        if raw != dest.read_bytes():
            raise ValueError("Thermal or return measurement differs from the stored result")
    else:
        dest.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest()[:12])
