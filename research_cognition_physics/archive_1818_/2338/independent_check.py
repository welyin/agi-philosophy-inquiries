"""One fixed material phase pulse checks matter-link entanglement through supplied work."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


def mean(rho, operator):
    return float(np.trace(rho @ operator).real)


def negativity(rho):
    partial = rho.reshape(2, 2, 2, 2).transpose(0, 3, 2, 1).reshape(4, 4)
    eigs = np.linalg.eigvalsh(partial)
    return -sum(eigs[eigs < 0])


def value(x):
    return round(float(x), 10) or 0.0


def calculate():
    eye = np.eye(2)
    x = np.array([[0., 1.], [1., 0.]])
    z = np.diag([1., -1.])
    phase = np.kron(z, eye)
    electric = np.kron(eye, x)
    gauss = phase @ electric
    interaction = np.kron(x, z)
    ja, jf = 2., 1.
    h = -ja * interaction - jf * electric
    np.testing.assert_allclose(phase @ h @ phase - h, 2*ja*interaction)
    init = np.array([1., 1., 0., 0.])/np.sqrt(2)
    t = np.pi/(2*np.hypot(ja, jf))
    e, vectors = np.linalg.eigh(h)
    state = (vectors*np.exp(-1j*t*e)) @ (vectors.conj().T @ init)
    ideal = np.outer(state, state.conj())
    classical = (ideal + phase @ ideal @ phase) / 2
    noisy = 0.88*ideal + 0.12*np.eye(4)/4
    rows = {}
    for name, rho in (("coherent", ideal), ("same_flux_and_matter_dephased", classical), ("12_percent_white_noise", noisy)):
        g = mean(rho, gauss)
        corr = mean(rho, interaction)
        work = mean(rho, phase @ h @ phase - h)
        neg = negativity(rho)
        cert = max(0., (abs(g)+abs(corr)-1)/2)
        assert cert <= neg + 1e-12
        rows[name] = {"moved_probability":value((1-mean(rho,phase))/2), "electric_X":value(mean(rho,electric)),
                      "G":value(g), "signed_kick_work_in_Jf":value(work),
                      "negativity_lower_from_work_and_G":value(cert), "exact_negativity":value(neg)}
    np.testing.assert_allclose(rows["coherent"]["signed_kick_work_in_Jf"], 2*(1-mean(ideal,electric)))
    np.testing.assert_allclose([negativity(ideal),negativity(classical)],[0.4,0.],atol=1e-12)
    # Boundary check: real product states saturate the separable bound for every angle.
    for angle in np.linspace(0., 2*np.pi, 65):
        local = np.array([np.cos(angle/2),np.sin(angle/2)])
        link = np.array([local.sum(), local[0]-local[1]])/np.sqrt(2)
        product = np.kron(local,link)
        rho = np.outer(product,product)
        np.testing.assert_allclose(abs(mean(rho,gauss))+abs(mean(rho,interaction)),1.,atol=1e-12)
    # Exemplary independent tolerances. An unmodelled norm v changes the work by at most 2v.
    g_tol, work_tol, v = .02, .04, .02
    r = rows["12_percent_white_noise"]
    corr_min = max(0., (abs(r["signed_kick_work_in_Jf"])-work_tol-2*v)/(2*ja))
    finite_lower = max(0., (abs(r["G"])-g_tol+corr_min-1)/2)
    return {"round":2338,"independent_example_Ja_over_Jf":ja/jf, "t_in_hbar_over_Jf":value(t),
            "states":rows, "illustrative_errors_for_G_work_and_odd_norm":[g_tol,work_tol,v],
            "noisy_state_negativity_lower_with_errors":value(finite_lower),"new_measured_counts":0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    raw = (json.dumps(calculate(), indent=2, allow_nan=False)+"\n").encode()
    dest = Path(__file__).with_name("independent_results.json")
    if check:
        if raw != dest.read_bytes():
            raise ValueError("2338 independent result changed")
    else:
        with dest.open("xb") as fp:
            fp.write(raw)
    print("2338 independent", sha256(raw).hexdigest()[:12])
