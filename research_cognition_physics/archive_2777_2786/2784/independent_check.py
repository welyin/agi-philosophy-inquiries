"""Propagate matrix units through four announced teleportation-gate branches."""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def run():
    cz = np.diag([1, 1, 1, -1])
    z_sender = np.diag([1, 1, -1, -1])
    late, early = [], []
    for r in (0, 1):
        for s in (0, 1):
            kraus = np.zeros((4, 4), dtype=complex)
            for x in (0, 1):
                for y in (0, 1):
                    for bell in (0, 1):
                        if bell ^ x != r:
                            continue
                        corrected_receiver_bit = bell ^ r
                        sign = (-1)**(corrected_receiver_bit * (s + y))
                        kraus[2*x+y, 2*x+y] += sign / 2
            early.append(kraus)
            late.append(z_sender @ kraus if s else kraus)
    assert all(np.allclose(k, cz / 2) for k in late)
    for i in range(4):
        for j in range(4):
            unit = np.zeros((4, 4))
            unit[i, j] = 1
            observed = sum(k @ unit @ k.conj().T for k in early)
            expected = cz @ unit @ cz
            assert np.allclose(observed, (expected + z_sender @ expected @ z_sender) / 2)
    # A phase-sensitive witness inside a fixed two-site system-plus-reference excitation sector.
    # Logical basis 0,1 represents local joint levels |0,1>, |1,0>.
    psi = np.array([1, 0, 1, 0], dtype=complex)/np.sqrt(2)
    rho = np.outer(psi, psi.conj())
    diff = cz @ rho @ cz - sum(k @ rho @ k.conj().T for k in early)
    trace_distance = float(sum(abs(np.linalg.eigvalsh(diff))) / 2)
    assert abs(trace_distance - 0.5) < 1e-12
    return {"restored_matrix_units": 16, "number_of_outcome_pairs": len(late),
            "early_trace_distance_witness": trace_distance}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    data = run()
    path = ROOT / "independent_results.json"
    if parser.parse_args().write:
        path.write_text(json.dumps(data, indent=2)+"\n", encoding="utf8")
    else:
        prior=json.loads(path.read_text(encoding="utf8"))
        for key in data:
            np.testing.assert_allclose(data[key],prior[key],atol=1e-12)
    print("2784: all matrix units and a fixed-energy early-window witness verified")
