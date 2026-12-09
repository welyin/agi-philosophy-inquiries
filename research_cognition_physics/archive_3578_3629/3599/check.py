import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT = "results.json"

def compute(spec):
    alpha_inv = spec["inverse_alpha"]
    y = alpha_inv/2
    rows = []
    for x, imag in [(0.,1.),(.5,np.sqrt(3)/2),(spec["theta_turns"],y)]:
        metric = np.array([[1.,-x],[-x,x*x+imag*imag]])
        automorphisms = []
        for entries in np.ndindex(*(2*spec["entry_bound"]+1,)*4):
            matrix = np.reshape(entries,(2,2))-spec["entry_bound"]
            if matrix[1,0] and round(abs(np.linalg.det(matrix)))==1 and np.allclose(matrix.T@metric@matrix,metric,atol=1e-10,rtol=0):
                automorphisms.append(matrix.tolist())
        rows.append(dict(real=x,imag=imag,charge_mixing_count=len(automorphisms),examples=automorphisms[:2]))
    return dict(inverse_alpha=alpha_inv, minimum_magnetic_to_electric_ratio=y*y,
                relative_energy_tolerance_floor=(y*y-1)/(y*y+1), finite_search=rows)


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
