import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT = "independent_results.json"

def evolve(h, t, state):
    energy, basis = np.linalg.eigh(h)
    return basis @ (np.exp(-1j * t * energy) * (basis.conj().T @ state))


def compute(cfg):
    m = cfg["levels"]
    shift = np.roll(np.eye(m), 1, axis=0)
    pos = np.arange(m)
    incidence = np.array([[-1, 0, 1], [1, -1, 0], [0, 1, -1]]) * cfg["strengths"]
    pair = np.eye(m).ravel() / np.sqrt(m)
    cargo = np.array([1, 1j, 0]) / np.sqrt(2)
    initial = np.kron(np.r_[cargo, np.zeros(3)], pair)
    out = []
    for sense, defect in [(1, 0.), (-1, 0.), (1, cfg["clock_defect"])]:
        clock = np.diag(np.exp(1j*(sense*2*np.pi*pos/m + defect*np.sin(2*np.pi*pos/m))))
        words = []
        for winding in cfg["windings"]:
            step = np.linalg.matrix_power(shift, winding)
            words.append(clock @ step @ clock.conj().T @ step.conj().T)
        tags = np.column_stack([np.kron(w, np.eye(m)) @ pair for w in words])
        gram = (incidence.T @ incidence) * (tags.conj().T @ tags)
        map_full = np.block([[incidence[a,i]*words[i] for i in range(3)] for a in range(3)])
        zero = np.zeros_like(map_full)
        h = np.block([[zero,map_full.conj().T],[map_full,zero]])
        # Each column of the partial reshape is the original, untouched partner.
        init_columns = initial.reshape(6*m,m)
        eig, vec = np.linalg.eigh(h)
        rows = []
        for t in cfg["windows"]:
            psi = vec @ (np.exp(-1j*t*eig)[:,None]*(vec.conj().T @ init_columns))
            matter = psi.reshape(6,m*m)
            rate = np.linalg.norm(matter[3:])**2
            overlap = np.linalg.norm(matter @ pair.conj())**2
            np.testing.assert_allclose(psi.conj().T @ psi, np.eye(m)/m, atol=2e-14)
            if defect == 0:
                phase_map = incidence * np.exp(sense*2j*np.pi*np.array(cfg["windings"])/m)
                reduced = np.block([[np.zeros((3,3)),phase_map.conj().T],
                                    [phase_map,np.zeros((3,3))]])
                predicted = evolve(reduced,t,np.r_[cargo,np.zeros(3)])
                np.testing.assert_allclose(matter,np.outer(predicted,pair),atol=2e-14)
            rows.append(dict(arrival=rate, original_reference_and_partner_fidelity=overlap))
        eig_gram = np.linalg.eigvalsh(gram)
        assert (eig_gram[0] > 1.e-6) == (defect != 0)
        out.append(dict(sense=sense, defect=defect, gram_spectrum=eig_gram.tolist(),
                        real_spectrum=np.linalg.eigvalsh(gram.real).tolist(), windows=rows))
    return {"samples":out}

def compare(actual, saved):
    if isinstance(actual, dict):
        assert actual.keys() == saved.keys()
        for key in actual:
            compare(actual[key], saved[key])
    elif isinstance(actual, list):
        assert len(actual) == len(saved)
        for x, y in zip(actual, saved):
            compare(x, y)
    else:
        np.testing.assert_allclose(actual, saved, rtol=2e-7, atol=1e-8)


if __name__ == "__main__":
    result = compute({"levels":8,"strengths":[1,0.8,1.1],"windings":[0,1,-1],"windows":[0.43,0.92],"clock_defect":0.6})
    output = HERE / OUTPUT
    if "--check" in sys.argv:
        compare(result, json.loads(output.read_bytes()))
    else:
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
