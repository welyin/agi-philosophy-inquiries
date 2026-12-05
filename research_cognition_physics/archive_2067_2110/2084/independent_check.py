"""Interrogate a joint energy offset using two existing coherent stops and a common dark material state."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
KEYS = ("00", "01", "10", "11")
DARK = np.kron(np.ones(2)/np.sqrt(2), np.eye(9)[6])
MIX = np.array([1., -1., -1., 1.])
TAU = 20.


def stop_hamiltonians(x, loaded, hidden):
    unit = np.diag(np.exp(2j*np.pi*np.arange(3)/3))
    cs = 2**(-.25)
    sn = np.sqrt(1-cs**2)
    turn = np.array([[cs, -sn, 0], [sn, cs, 0], [0, 0, 1]])
    smooth = 3*x**2-2*x**3
    hs = []
    for a, left in enumerate((np.eye(3), unit)):
        for b, right in enumerate((np.eye(3), turn@unit@turn.T)):
            u, v = left.ravel()/np.sqrt(3), right.ravel()/np.sqrt(3)
            h = np.block([[-np.outer(u,u.conj()), -.5*np.eye(9)],
                          [-.5*np.eye(9), -np.outer(v,v.conj())]])
            # Ordinary radius-dependent biases are deliberately unequal for the two stops.
            background = .07 + .09*x + (.31+.2*x)*a - (.4+.07*x)*b
            h = (h if loaded else np.zeros_like(h)) + np.eye(18)*(
                background + (.04 + .03*x)*a*b + loaded*hidden*smooth*a*b)
            hs.append(h)
    return hs


def run_echo(hs):
    psi = np.zeros((4, 18), complex)
    psi[[0, 2]] = DARK/np.sqrt(2)
    highs, lows, spectra, evolutions = [], [], [], []
    for h in hs:
        values, vectors = np.linalg.eigh(h)
        dark_energy = np.vdot(DARK, h@DARK).real
        np.testing.assert_allclose(h@DARK, dark_energy*DARK, atol=1e-13)
        highs.append(dark_energy)
        lows.append(values[0])
        spectra.append(values-values[0])
        evolutions.append((vectors*np.exp(-.5j*TAU*values))@vectors.conj().T)
    for _ in range(2):
        held = np.array([u@v for u,v in zip(evolutions, psi)])
        psi = held[[3, 2, 1, 0]]
    plus = np.vdot(psi[0], psi[2])
    phi = (TAU/2)*np.dot(MIX, highs)
    np.testing.assert_allclose(2*plus, np.exp(1j*phi), atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(psi[[1,3]]), 0)
    return {"x":2*plus.real, "y":2*plus.imag, "low":np.dot(MIX,lows),
            "gap":np.dot(MIX,np.subtract(highs,lows)), "spectra":np.array(spectra)}


def result():
    p = json.loads((HERE.parent/"2083"/"results.json").read_bytes())
    work = abs(p["external_expansion_work_binding_J"])
    hplanck = 6.62607015e-34
    phase = work*np.pi/hplanck  # one second, with echo prefactor 1/(2 hbar)
    energy = json.loads((HERE.parent/"2077"/"results.json").read_bytes())["passive_and_pulsed"]
    measured = {}
    for hidden in (0., .1):
        for loaded in (True, False):
            measured[hidden, loaded] = [run_echo(stop_hamiltonians(x, loaded, hidden)) for x in (0., 1.)]
    for radius_index in (0,1):
        base, alt = [measured[k,True][radius_index] for k in (0., .1)]
        np.testing.assert_allclose(base["spectra"],alt["spectra"],atol=3e-14)
    mixed = lambda row: row[1]-row[0]
    def reconstruct(hidden, loaded):
        rows = measured[hidden,loaded]
        # All generated phase increments in this benchmark lie within the principal interval.
        osc = [complex(r["x"],r["y"]) for r in rows]
        relative = np.angle(osc[1]*osc[0].conjugate())
        recovered = 2*relative/TAU - mixed([r["gap"] for r in rows])
        np.testing.assert_allclose(recovered, mixed([r["low"] for r in rows]), atol=2e-14)
        return recovered
    for k in (0., .1):
        empty = reconstruct(k,False)
        np.testing.assert_allclose(reconstruct(k,True)-empty, k, atol=2e-14)
        ground = [energy[key]["energy_over_g"] for key in KEYS]
        np.testing.assert_allclose(measured[k,True][0]["gap"], -np.dot(MIX,ground), atol=2e-12)
    a, b = (measured[k,True][1] for k in (0., .1))
    phase_diff = np.angle(complex(b["x"], b["y"])*complex(a["x"],-a["y"]))
    np.testing.assert_allclose(phase_diff, 1., atol=2e-14)
    return {"interrogation_time_in_hbar_over_g":TAU,
            "added_loaded_joint_scalar_over_g":.1, "added_endpoint_forces": [0.,0.],
            "filled_minus_empty_reconstructed_outward_work_over_g":
                [round(reconstruct(k,True)-reconstruct(k,False),10)+0. for k in (0.,.1)],
            "phase_difference_rad":round(phase_diff,10),
            "referenced_probability_plus_y":[.5,round((1+np.sin(phase_diff))/2,10)],
            "one_second_echo_for_2083_binding_work_rad":float(f"{phase:.9g}"),
            "ideal_independent_binary_trials_for_unit_SNR_one_setting":float(f"{1/phase**2:.9g}")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    path = HERE/"independent_results.json"
    output = (json.dumps(result(),indent=2)+"\n").encode()
    if parser.parse_args().check:
        assert path.read_bytes() == output
    else:
        path.write_bytes(output)
    print("2084 coherent stops",hashlib.sha256(output).hexdigest()[:12])
