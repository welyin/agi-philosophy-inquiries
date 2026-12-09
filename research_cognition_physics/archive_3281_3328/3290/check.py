"""Surface sheet and interior degree-two lunar source, common radius."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))


def continuity_test():
    # Synthetic dimensionless compressible body: u Y er + v grad_s Y.
    nodes, weights = np.polynomial.legendre.leggauss(12)
    edges = [0., .7, .95, 1.]
    layers = [(4.,-.25),(3.1,-.12),(2.55,-.08)]
    def u(r):
        return r + .2*r**3
    def v(r):
        return .43*r - .04*r**3
    bulk = sheets = material = 0.
    for i, (intercept, gradient) in enumerate(layers):
        lo, hi = edges[i:i+2]
        r = lo + (hi-lo)*(1+nodes)/2
        dr = weights*(hi-lo)/2
        rho = intercept + gradient*r**2
        du = 1 + .6*r**2
        delta = -2*gradient*r*u(r) - rho*(du + 2*u(r)/r - 6*v(r)/r)
        bulk += dr @ (r**4*delta)
        material += dr @ (r**3*rho*(2*u(r)+6*v(r)))
        outside = 0 if i==len(layers)-1 else layers[i+1][0]+layers[i+1][1]*hi**2
        sheets += (intercept+gradient*hi**2-outside)*u(hi)*hi**4
    np.testing.assert_allclose(material, bulk+sheets, atol=3e-14)
    return {"bulk": bulk, "interface_and_surface_sheets": sheets, "whole_material_integral": material}


def calculate():
    rt = CFG["lola_reference_km"]
    rm = CFG["mean_topographic_reference_km"]
    rk = CFG["grail_reference_km"]
    k0, sk0 = CFG["monthly_k2_with_quoted_error"]
    k, sk = k0*(rk/rt)**5, sk0*(rk/rt)**5
    mean0, smean0 = CFG["mean_density_kg_m3_with_quoted_error"]
    mean, smean = mean0*(rm/rt)**3, smean0*(rm/rt)**3
    h, sh = CFG["periodic_h2_with_quoted_error"]
    rho = CFG["highland_bulk_density_kg_m3"]
    sensitivity = CFG["surface_density_sensitivity_kg_m3"]
    def readouts(kk, hh, avg, surface):
        ks = 3*surface*hh/(5*avg)
        required = 5*avg*kk/(3*hh)
        return {"surface_k": ks, "interior_k": kk-ks, "interior_fraction_of_k": 1-ks/kk,
                "all_source_equivalent_density": required, "interior_equivalent_density": required-surface}
    center = readouts(k,h,mean,rho)
    def interval(n, surface_values):
        cases = [readouts(kk, hh, avg, s)
                 for kk,hh,avg,s in product([k-n*sk,k+n*sk], [h-n*sh,h+n*sh],
                                            [mean-n*smean,mean+n*smean],surface_values)]
        return {key: [min(row[key] for row in cases),max(row[key] for row in cases)] for key in center}
    null_h = 5*k/3
    layered_h = CFG["published_gpm_models_h2_at_mean_radius"]*(rm/rt)**4
    return {"common_reference_km": rt, "rescaled_k2": k, "rescaled_k2_error": sk, "rescaled_mean_density": mean,
            "surface_g_m_s2": 1000*CFG["lunar_mu_km3_s2"]/rt**2, "k_shift_from_1738_convention": k-k0,
            "surface_only_prediction_and_residual": center,
            "equivalent_interior_sheet_kg_m2_per_example_displacement":
                center["interior_equivalent_density"]*CFG["example_surface_harmonic_displacement_m"],
            "homogeneous_incompressible_k_from_altimetry": .6*h, "homogeneous_k_residual": k-.6*h,
            "homogeneous_h_from_gravity": null_h, "altimetry_minus_homogeneous_h": h-null_h,
            "published_layered_h_after_radius_conversion": layered_h, "altimetry_minus_layered_h": h-layered_h,
            "fixed_highland_boxes": {str(n):interval(n,[rho]) for n in (1,2)},
            "wider_surface_density_boxes": {str(n):interval(n,sensitivity) for n in (1,2,3)},
            "synthetic_continuity_check": continuity_test()}


def clean(x):
    if isinstance(x, dict):
        return {key:clean(val) for key,val in x.items()}
    if isinstance(x, list):
        return [clean(val) for val in x]
    return float(f"{x:.10g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    target=HERE/"results.json"
    data=clean(calculate())
    if parser.parse_args().check:
        assert data==json.loads(target.read_text(encoding="utf-8"))
        print("3290 lunar quadrupole budgets, radius conventions and bounds passed")
    else:
        target.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
