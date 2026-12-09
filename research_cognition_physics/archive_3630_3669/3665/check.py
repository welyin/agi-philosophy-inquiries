import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT = "results.json"

def shape_and_tangent(s,h,ds,dh):
    e = np.exp(s)
    unit = np.array([[e,e*h],[e*h,1/e+e*h*h]])
    tangent = ds*np.array([[e,e*h],[e*h,-1/e+e*h*h]])+dh*e*np.array([[0,1],[1,2*h]])
    return unit,tangent


def norm(unit,tangent):
    mixed = np.linalg.solve(unit,tangent)
    return np.trace(mixed@mixed)/2


def compute(cfg):
    prior = json.loads((HERE/cfg["geometry_prior"]).read_bytes())
    a = prior["u"]*prior["coupling"]**2
    c = 1/a
    shape,tangent = shape_and_tangent(*cfg["aspect_sample"])
    s,h,ds,dh = cfg["aspect_sample"]
    relabel = np.array(cfg["basis_relabel"])
    assert abs(np.linalg.det(relabel)-1)<1e-12
    raw = norm(shape,tangent)
    cov = norm(relabel.T@shape@relabel,relabel.T@tangent@relabel)
    assert abs(raw-cov)<1e-12 and abs(raw-ds**2-np.exp(2*s)*dh**2)<1e-12

    def density(area, area_z, p_rod, p_shape, ref_area=None):
        # Values at arbitrary jets, including curvature; fixed L and A''/L-L'A'/L².
        L, rod_grad, d2_ratio, p_area = 1.3, .23, -.48, .29
        stiffness = area*(area/ref_area)**.4 if ref_area is not None else area
        blocks = [-a*p_rod*p_area, L*a*p_rod**2/(4*area), c*d2_ratio*area,
                  -c*area_z**2/(4*L*area), .13*L*area,
                  .5*p_shape**2/(L*stiffness), stiffness*raw/(2*L)]
        return np.array(blocks)

    copy_errors=[]
    background_errors=[]
    textured_single=[]
    textured_multiple=[]
    for A in cfg["areas"]:
        for copies in cfg["copy_counts"]:
            args = (A,.64*A,.73,.59)
            scaled = tuple(v*copies for v in args)
            copy_errors.append(max(abs(density(*scaled)-copies*density(*args))))
            background_errors.append(max(abs(density(*scaled,ref_area=copies)
                                         -copies*density(*args,ref_area=1.))))
            # Only K(A) varied, with its inertia reciprocal fixed by common displacement.
            def modulus(x):
                return x*(1+cfg["texture_amplitude"]*np.sin(2*np.pi*np.log2(x)))
            rel = modulus(copies*A)/(copies*modulus(A))-1
            (textured_single if copies==2 else textured_multiple).append(rel)
    assert max(copy_errors)<1e-11 and max(background_errors)<1e-11
    assert max(abs(np.array(textured_single)))<1e-12 and max(abs(np.array(textured_multiple)))>.1
    rows=[]
    for stretch in cfg["initial_elongations"]:
        beta = cfg["base_beta"]*stretch**2
        area_end = np.cos(np.sqrt(.75*beta)*cfg["half_slab"])**(4/3)
        rows.append(dict(center_accel=-beta,edge_area=area_end,
                         material_shear_energy_multiple=stretch**2))
    return dict(norm_in_first_basis=raw,norm_in_second_basis=cov,copy_error=max(copy_errors),
                retained_reference_copy_error=max(background_errors),
                doubling_deviation=textured_single,tripling_deviation=textured_multiple,
                sections=rows)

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
