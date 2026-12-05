"""Optimize the fixed late arrival flag and verify a model of the early instrument."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SPEC = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
I = np.eye(2)
X = np.array([[0., 1.], [1., 0.]])
Z = np.diag([1., -1.])


def observable(v):
    return v[0] * X + v[1] * Z


def closest_on_ellipse(target, radii):
    if np.linalg.norm(target / radii) <= 1 + 1e-14:
        return target.copy()
    def scaled_norm(lam):
        return np.linalg.norm(target * radii / (radii**2 + lam))
    low, high = 0., 1.
    while scaled_norm(high) > 1:
        high *= 2
    for _ in range(70):
        mid = (low + high) / 2
        if scaled_norm(mid) > 1:
            low = mid
        else:
            high = mid
    return target * radii**2 / (radii**2 + high)


def evaluate():
    eta, g = SPEC["early_sharpness"], SPEC["late_contrast"]
    e = [(I+s*eta*Z)/2 for s in (1,-1)]
    k = [np.diag(np.sqrt(np.diag(effect))) for effect in e]
    radii = np.array([math.sqrt(1-eta**2), 1.])
    angles = np.linspace(0, math.pi, 24001)
    ellipse = radii[:, None] * np.stack([np.sin(angles), np.cos(angles)])
    tests = []
    for degree in SPEC["direction_angles"]:
        angle = math.radians(degree)
        n = np.array([math.sin(angle), math.cos(angle)])
        b = closest_on_ellipse(n, radii)
        m = b / radii
        assert np.isclose(np.linalg.norm(m), 1)
        half = (angle - math.atan2(m[0], m[1])) / 2
        rotation = np.array([[math.cos(half), -math.sin(half)],
                             [math.sin(half), math.cos(half)]])
        f = (I + g*observable(n))/2
        final = sum(op @ rotation.T @ f @ rotation @ op for op in k)
        assert np.allclose(final, (I+g*observable(b))/2)
        error = max(abs(np.linalg.eigvalsh(final-f)))
        brute = g * np.min(np.linalg.norm(n[:, None]-ellipse, axis=0)) / 2
        assert abs(error-brute) < 1e-6
        tests.append({"angle_degrees": degree, "minimum_error": round(float(error), 9)})
    effects = {(s,t): (I + s*eta*Z + t*g*X)/4 for s in (1,-1) for t in (1,-1)}
    assert min(np.linalg.eigvalsh(q).min() for q in effects.values()) >= -1e-13
    assert np.allclose(effects[1,1]+effects[1,-1],e[0])
    f = (I+g*X)/2
    assert np.allclose(effects[1,1]+effects[-1,1],f)
    plus = (I+X)/2
    after = sum(op @ plus @ op for op in k)
    before_p = np.trace(f @ plus).real
    after_p = np.trace(f @ after).real
    assert np.isclose(before_p-after_p,g*(1-radii[0])/2)

    f = (I+X)/2
    p = (I+Z)/2
    rho = (I-(X+Z)/math.sqrt(2))/2
    joint = [np.trace(f @ op @ rho @ op).real for op in k]
    signed = (np.trace(f @ rho).real+(joint[0]-joint[1])/eta)/2
    assert np.isclose(signed,np.trace(f @ p @ rho).real)
    assert np.isclose(signed,(1-math.sqrt(2))/4)
    return {"round":2737, "directions":tests, "compatible_replacement_povm":True,
            "fixed_late_probability_without_meter":round(float(before_p),8),
            "fixed_late_probability_with_meter":round(float(after_p),8),
            "signed_early_occupancy_and_late_flag":round(float(signed),9)}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    raw=(json.dumps(evaluate(),indent=2)+"\n").encode()
    target=HERE/"results.json"
    if args.check:
        assert raw==target.read_bytes()
    else:
        target.write_bytes(raw)
    print("2737 verified", hashlib.sha256(raw).hexdigest()[:12])


if __name__=="__main__":
    main()
