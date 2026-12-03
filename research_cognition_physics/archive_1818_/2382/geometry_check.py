"""Exact geometry and double-reversal holdouts in the stated film submodel."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def diagonal_measure(b, dz, shear, longitudinal):
    plus = (b+shear)**2+(dz+longitudinal)**2
    minus = (-b+shear)**2+(dz+longitudinal)**2
    return (plus-minus)/(4*b)


def paired_intensity(z, weights, shear, expansion, q, g):
    return float(abs(weights @ np.exp(1j*(q*(z+expansion)+g*shear)))**2)


def compute():
    # Dimensionless synthetic amplitudes; the numbers are not film measurements.
    layer = np.arange(14,dtype=float)
    weights = np.exp(-layer/17)
    shear = .025*np.exp(-((layer-3.2)/2.5)**2)
    expansion = .019*np.exp(-layer/7)
    q,g = .32,3.7
    signs = np.array([1,-1])
    intensities = np.array([[paired_intensity(layer,weights,m*shear,expansion,q,s*g)
                             for m in signs] for s in signs])
    assert np.allclose(intensities,intensities[::-1,::-1])
    assert abs(intensities[0,0]-intensities[0,1]) > .05
    relative = intensities[0,0]/intensities[0,1]
    measured = intensities * np.array([.45,.72])[:,None]*np.array([.83,1.1])[None,:]
    cross_ratio = measured[0,0]*measured[1,1]/(measured[0,1]*measured[1,0])
    assert np.isclose(cross_ratio,relative**2)
    common = paired_intensity(layer,weights,np.full_like(layer,.12),expansion,q,g)
    zero = paired_intensity(layer,weights,0*shear,expansion,q,g)
    assert np.isclose(common,zero)
    assert np.isclose(diagonal_measure(2,.7,-.04,.09),-.04)
    # At one instant the exact induced 2D metric is a Gram matrix.
    du, dw = .6,.13
    jacobian = np.array([[1,du],[0,1+dw]])
    metric = jacobian.T@jacobian
    assert np.isclose(np.linalg.det(metric),(1+dw)**2)
    return {"data":"dimensionless synthetic response; identities exact under stated assumptions",
            "intensities":intensities.round(8).tolist(),
            "gain_free_double_ratio":round(cross_ratio,8),
            "diagonal_recovered_shear":round(diagonal_measure(2,.7,-.04,.09),8),
            "uniform_transverse_translation_changes_intensity":False}


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    raw = (json.dumps(compute(),indent=2)+"\n").encode()
    path = HERE/"geometry_results.json"
    if args.check or path.exists():
        if path.read_bytes()!=raw:
            raise ValueError("Frozen geometry check differs")
    else:
        with path.open("xb") as output:
            output.write(raw)
    print("2382 geometry",hashlib.sha256(raw).hexdigest()[:12])
