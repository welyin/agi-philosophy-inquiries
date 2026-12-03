"""Four active reservoir words as a collective clock, receipt and protected address."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0,-1j],[1j,0]], dtype=complex)
I = np.eye(2)
WGT = np.array([i.bit_count() for i in range(16)])


def lift(ops):
    out = np.ones((1,1))
    for op in ops:
        out = np.kron(out, op)
    return out


def simultaneous(op):
    return lift([op] * 4)


def rotation(axis, a):
    return np.cos(a/2)*I - 1j*np.sin(a/2)*axis


def data_for_spin(cfg):
    first = np.eye(16)[:, WGT == 1]
    uniform = first@np.ones(4)/2
    logical = np.zeros((4,3))
    for i in range(3):
        logical[:i+1,i] = 1
        logical[i+1,i] = -(i+1)
        logical[:,i] /= math.sqrt((i+1)*(i+2))
    v0 = first@logical
    raise_one = np.array([[0,0],[1,0]])
    up = sum(lift([raise_one if j == k else I for j in range(4)]) for k in range(4))
    layers = [v0, up@v0/math.sqrt(2), up@up@v0/2]
    v = np.column_stack(layers)
    assert np.linalg.norm(v.T@v - np.eye(9)) < 2e-13
    w_filter = simultaneous(rotation(X,2*cfg["spin_filter_theta_over_pi"]*math.pi))
    k = first.T@w_filter@first
    assert np.allclose(k, .75*(np.eye(4)-np.ones((4,4))/4))
    accepted_mixture = np.sum(abs(k)**2)/4
    pulse = simultaneous(rotation(X, math.pi/2))
    restore_flip = simultaneous(X)
    assert np.allclose(restore_flip@layers[2],-v0)
    center = pulse@layers[1]
    assert np.linalg.norm(center[WGT == 2]) < 1e-13
    for j in (0,2):
        a = layers[j].T@center
        assert np.allclose(a, a[0,0]*np.eye(3))
        assert np.isclose(abs(a[0,0])**2,.5)
    ramsey = {}
    for phase in cfg["clock_test_phases_rad"]:
        d = np.diag([1,np.exp(-1j*phase)])
        cycle = simultaneous(rotation(Y,-math.pi/2)@d@rotation(X, math.pi/2))
        end = cycle@v0
        p = (1+math.sin(phase))/2
        probabilities = []
        for j,w in enumerate(layers):
            a = w.T@end
            assert np.allclose(a,a[0,0]*np.eye(3))
            prob = float(abs(a[0,0])**2)
            assert np.isclose(prob,math.comb(2,j)*p**j*(1-p)**(2-j))
            probabilities.append(round(prob,12))
        assert np.linalg.norm((np.eye(16)-v@v.T)@end) < 1e-12
        ramsey[str(phase)] = probabilities
    ph = cfg["address_phase_holdout_rad"]
    unequal = np.diag(np.exp(-1j*ph*np.array([(x & 1)>0 for x in range(16)])))
    diff = first@np.array([1,-1,0,0])/math.sqrt(2)
    leak = float(abs(uniform.T@unequal@diff)**2)
    assert np.isclose(leak, .5*math.sin(ph/2)**2)
    bell_return = 0.
    for perm in itertools.permutations(range(4)):
        mat = logical.T@np.eye(4)[:,perm]@logical
        bell_return += abs(np.trace(mat)/3)**2/24
    assert np.isclose(bell_return,1/9)
    return {"conditional_filter_probability":round(float(accepted_mixture),12),
            "clock_probabilities_by_phase":ramsey,
            "probability_leaking_to_symmetric_on_unequal_single_phase":round(leak,12),
            "bell_return_after_invisible_random_address_permutation":round(bell_return,12)}


def kernels(z, geom):
    weighted = []
    for s,u in itertools.product((-1,1),repeat=2):
        rho = geom["radius_m"] + s*geom["radial_width_m"]/2
        h = u*geom["vertical_height_m"]/2
        r = math.hypot(rho,z-h)
        weighted.append((-s*u/r, s*u*(h-z)/r**3))
    return np.sum(weighted,axis=0)


def clean(x):
    return float(f"{x:.12g}")


def report():
    cfg = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    geom = json.loads((HERE/cfg["ring_geometry"]).read_text(encoding="utf-8"))
    previous = json.loads((HERE/cfg["earlier_source_inventory"]).read_text(encoding="utf-8"))
    source = previous["original_inventory_probability_F1_L4"]
    spin = data_for_spin(cfg)
    f = spin["conditional_filter_probability"]
    stats = {"all_starts_filtered_clock":clean(source*f),
             "all_starts_filtered_and_plus_two_at_zero_phase":clean(source*f/4)}
    prefactor = cfg["G_m3_kg_s2"] * cfg["small_source_mass_kg"] / cfg["c_m_s"]**2
    hbar = cfg["planck_J_s"]/(2*math.pi)
    zs = geom["test_heights_m"]+[cfg["third_test_height_m"]]
    rows = {}
    for z in zs:
        d,g = kernels(z,geom)
        eps = 2e-5
        deriv = (kernels(z+eps,geom)[0] - kernels(z-eps,geom)[0])/(2*eps)
        assert abs(deriv+g)<3e-9
        assert np.allclose(kernels(-z,geom),[-d,g])
        phase = prefactor*cfg["illustrative_reservoir_gap_eV"]*cfg["eV_J"]*cfg["dwell_time_s"]*d/hbar
        rows[str(z)] = {"gap_per_GMDelta_over_c2_per_m":clean(d),
                       "axial_acceleration_per_GDelta_over_c2_per_m2":clean(g),
                       "example_phase_rad":clean(phase)}
    quadrature = []
    nodes,weights = np.polynomial.legendre.leggauss(36)
    for zl,zr in zip(zs,zs[1:]):
        mid=(zl+zr)/2
        integral = (zr-zl)/2*sum(w*kernels(mid+(zr-zl)*t/2,geom)[1] for t,w in zip(nodes,weights))
        diff = kernels(zr,geom)[0] - kernels(zl,geom)[0]
        assert abs(diff+integral)<1e-13
        quadrature.append({"interval_m":[zl,zr],"normalized_gap_difference":clean(diff),
                           "integrated_normalized_force":clean(integral)})
    phase = rows[str(zs[1])]["example_phase_rad"]
    return {"round":2533, "spin":spin, "inventory":stats,"geometrical_prediction":rows,
            "integral_reciprocity":quadrature,
            "ideal_accepted_launches_1sigma_local_phase_scale":clean(1/(2*phase**2)),
            "phase_ratio_third_over_second":clean(kernels(zs[2],geom)[0]/kernels(zs[1],geom)[0])}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    verify=parser.parse_args().check
    data=json.dumps(report(),indent=2,sort_keys=True,ensure_ascii=False)+"\n"
    save=HERE/"results.json"
    if verify:
        if save.read_text(encoding="utf-8") != data:
            raise SystemExit("2533 result mismatch")
    else:
        save.write_text(data,encoding="utf-8")
    print("2533 main",hashlib.sha256(data.encode()).hexdigest()[:12])

