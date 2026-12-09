import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT = "results.json"

def spectrum(locks, stiffness, charge, mom):
    M2 = 2*np.pi*locks.T @ np.diag(stiffness**2) @ locks
    mass2,basis=np.linalg.eigh(M2)
    assert abs(mass2[0]) < 1e-9 and mass2[1]>0
    norm=2*np.pi*(charge@basis)**2
    heavy=norm[1:].sum()/norm[0]
    z=mom**2
    probe=np.sum((norm[1:]/norm[0])*z/(z+mass2[1:]))
    floor=heavy*z/(z+mass2[-1])
    assert probe >= floor-1e-12
    direct=z*charge@np.linalg.solve(z*np.eye(len(charge))+M2,charge)*2*np.pi/norm[0]-1
    np.testing.assert_allclose(probe,direct,rtol=2e-10)
    return dict(alpha_inverse=4*np.pi/norm[0], heavy_to_massless=heavy, masses=np.sqrt(mass2[1:]).tolist(),
                massive_weight_over_massless=(norm[1:]/norm[0]).tolist(), probe_excess=probe,
                floor_at_registered_mom=floor, direct_current_response=direct)

def compute(spec):
    locks=np.array(spec["locks"]); p=np.array(spec["primitive"]); charge=np.array(spec["source"])
    assert np.all(locks@p==0) and np.gcd.reduce(abs(p))==1 and np.linalg.matrix_rank(locks)==len(p)-1
    answers=[spectrum(locks,np.array(s),charge,spec["probe_momentum"]) for s in spec["stiffness_choices"]]
    expected=2*(p@p)/(charge@p)**2
    np.testing.assert_allclose([a["alpha_inverse"] for a in answers], expected)
    inv=spec["measured_inverse_alpha"]
    return dict(lattice_integer_norm2=int(p@p), cases=answers, primitive_inverse_gap=abs(2*round(inv/2)-inv),
                charge_three_inverse_gap=abs(2*round(9*inv/2)/9-inv))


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
    result = compute(json.loads((HERE / "inputs.json").read_bytes()))
    output = HERE / OUTPUT
    if "--check" in sys.argv:
        compare(result, json.loads(output.read_bytes()))
    else:
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
