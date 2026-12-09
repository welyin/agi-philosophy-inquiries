import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def differences(values):
    return [values[i] - 2 * values[i - 1] + values[i - 2] for i in (2, 3)]


def evaluate(config):
    gaps = np.array(config["gaps"])
    detunings = gaps * (2 * np.array(config["pointer_A"]) - 1)
    delta, shifted = detunings
    g = delta - shifted
    ts = np.sqrt(gaps**2 - detunings**2) / 2
    t = float(ts[0])
    wc = config["cavity_frequency"]
    wa = wc + delta
    M = config["fock_M"]
    gamma = config["vacuum_rabi_matrix_element"]
    assert np.allclose(ts, gamma * math.sqrt(M), atol=1e-12)
    left, right = math.pi / 2, math.pi
    for _ in range(55):
        middle = (left + right) / 2
        if 1 + middle / math.tan(middle) > 0:
            left = middle
        else:
            right = middle
    theta = (left + right) / 2
    xa = theta / math.pi
    tau = math.pi / gaps[1]
    width = config["width_carrier_periods"] * (2 * math.pi / wc)

    def probabilities(n, m, vac):
        if m == 0:
            return 0.0, 0.0, 0.0
        coupling = vac * math.sqrt(m)
        gap = math.hypot(delta - g * n, 2 * coupling)
        stat = (1 - (delta - g * n) / gap) / 2
        amp = (2 * coupling / gap) ** 2
        center = amp * math.sin(gap * tau / 2) ** 2
        window = amp * (1 - math.cos(gap * tau) * np.sinc(gap * width / (2 * math.pi))) / 2
        return stat, center, window

    cavities = []
    for device, (L, mode, area) in enumerate(config["cavities_L_mode_area"]):
        assert abs(wc / L + config["empty_frequency_length_slopes"][device]) < 1e-12
        def local(length):
            w = 100 * mode / length
            h = gamma * math.sqrt(w / wc / (area * length)) * math.sin(mode * math.pi * xa / length) / math.sin(theta)
            return w, h
        w0, h0 = local(L)
        assert abs(w0 - wc) + abs(h0 - gamma) < 1e-12
        rows = []
        for n in config["occupations"]:
            def block(length):
                w, h = local(length)
                return np.array([[g*n, -h*math.sqrt(M)], [-h*math.sqrt(M), wa-w]])
            energies, states = np.linalg.eigh(block(L))
            a, b = states[:, 0]
            p, center, window = probabilities(n, M, gamma)
            assert abs(b*b - p) < 2e-14
            step = 1e-6 * L
            df = (np.linalg.eigvalsh(block(L + step))[0] -
                  np.linalg.eigvalsh(block(L - step))[0]) / (2 * step)
            force = wc / L * (M - p)
            assert abs(force - (M*wc/L - df)) < 2e-6
            pump = wc * (M - p)
            material = g*n*(1-p) + wa*p
            coupling = -2*t*a*b
            assert abs(pump + material + coupling - (wc*M + energies[0])) < 1e-11
            # Propagate both eigenvectors and quadrature-average the recorded block.
            nodes, weights = np.polynomial.legendre.leggauss(12)
            timed_b = (states[1, :] * states[0, :]) @ np.exp(-1j*energies[:, None]*(tau + nodes*width/2))
            assert abs(np.dot(weights, abs(timed_b)**2)/2 - window) < 1e-13
            changes = [-wc*window, (wa-g*n)*window, -(delta-g*n)*window]
            assert abs(sum(changes)) < 1e-12
            rows.append({"n": n, "pB_low": p, "pB_pulse_center": center, "pB_window": window,
                         "force_low": force, "force_window": wc/L*(M-window),
                         "force_HF": M*wc/L-df, "energy_low_pump_matter_exchange": [pump,material,coupling],
                         "energy_change_window_pump_matter_exchange": changes})
        cavities.append({"length": L, "area": area, "rows": rows, **{
            "d2_"+field: differences([r[field] for r in rows])
            for field in ("force_low","force_window")}})

    coherent = []
    for mean in config["poisson_means"]:
        K = math.ceil(mean + 14*math.sqrt(mean) + 40)
        weight = np.exp([-mean + k*math.log(mean)-math.lgamma(k+1) for k in range(K+1)])
        assert abs(sum(weight)-1) < 2e-12
        weight /= sum(weight)
        modes = np.arange(K + 1)
        table = []
        trial_vars = []
        for n in config["occupations"]:
            obs = np.array([probabilities(n,k,t/math.sqrt(mean)) for k in range(K+1)])
            table.append(weight @ obs)
            # At the central instant a photon-number sample equals k or k-1.
            p = obs[:, 1]
            trial_vars.append(float(weight @ ((modes-mean)**2 - 2*(modes-mean)*p + p) - (weight@p)**2))
        forces = -wc*np.array(table)
        coherent.append({"mean": mean,"vacuum_matrix_element": t/math.sqrt(mean),
                         "tail_bound": math.exp(-mean+(K+1)*(1+math.log(mean/(K+1)))),
                         "d2_low": differences(forces[:, 0]), "d2_center": differences(forces[:,1]),
                         "d2_window": differences(forces[:,2]), "photon_count_variance_center":trial_vars})
    return {"g":g, "delta":delta, "t":t,"theta":theta,"x_site":xa,"clock_center":tau,"width":width,
            "cavities":cavities,"coherent":coherent}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = evaluate(json.loads((HERE/"inputs.json").read_text(encoding="utf-8")))
    path = HERE/"results.json"
    if args.check:
        def compare(a,b):
            if isinstance(a,dict):
                assert a.keys()==b.keys()
                for k in a:
                    compare(a[k],b[k])
            elif isinstance(a,list):
                assert len(a)==len(b)
                for x,y in zip(a,b):
                    compare(x,y)
            else:
                assert math.isclose(a,b,rel_tol=3e-10,abs_tol=3e-8), (a,b)
        compare(result,json.loads(path.read_text(encoding="utf-8")))
        print("3307 OK")
    else:
        path.write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
