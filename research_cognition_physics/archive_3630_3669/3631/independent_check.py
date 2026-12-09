import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT = "results.json"

def compute():
    rho=3.584  # 10^3 kg/m^3. Speeds in km/s give GPa.
    c11=rho*9.112**2
    c44=rho*6.592**2
    c12=c11-2*rho*5.319**2
    bulk=(c11+2*c12)/3
    upper=(c11-c12+3*c44)/5
    lower=5/(4/(c11-c12)+3/c44)
    young=lambda shear:9*bulk*shear/(3*bulk+shear)
    measured_e,measured_g=305.,129.
    a,b=lower,upper
    for _ in range(70):
        m=(a+b)/2
        if young(m)/measured_e-1>1-m/measured_g:
            b=m
        else:a=m
    mid=(a+b)/2
    needed=young(mid)/measured_e-1
    np.testing.assert_allclose([young(mid)/measured_e,mid/measured_g],[1+needed,1-needed])
    return dict(single_crystal_GPa=[c11,c12,c44],adiabatic_bulk_GPa=bulk,
                isotropic_shear_bounds_GPa=[lower,upper],young_bounds_GPa=[young(lower),young(upper)],
                independent_polycrystal_GPa=[measured_e,measured_g],
                independent_bulk_from_pair_GPa=measured_e*measured_g/(3*(3*measured_g-measured_e)),
                predicted_young_at_measured_shear_GPa=young(measured_g),
                minimum_joint_relative_tolerance=needed)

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
    result = compute()
    output = HERE / "independent_results.json"
    if "--check" in sys.argv:
        compare(result, json.loads(output.read_bytes()))
    else:
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
