"""Positive spectral sum for a real neutral coordinate and its two-photon source."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def calculate():
    inputs=json.loads((HERE/"independent_inputs.json").read_bytes())
    s=inputs["zero_point_coordinate"]
    j=np.array(inputs["harmonics"],dtype=float)
    a=np.cross(j,j*np.exp(-.5*(j*s)**2))
    a*=inputs["maximum_sum_of_slope_changes"]/sum(abs(j*a))
    assert min(1+np.cos(np.outer(np.linspace(-np.pi,np.pi,1025),j))@(j*a)) > .14
    def matrix_element(n):
        if n%2==0:
            return 0.
        addition=a@((j*s)**n*np.exp(-.5*(j*s)**2))
        return (s if n==1 else 0.)+(-1)**((n-1)//2)*addition/math.sqrt(math.factorial(n))
    # Oscillator ground density on the real displacement, no periodic seam.
    nodes,weights=np.polynomial.hermite.hermgauss(96)
    x=np.sqrt(2)*s*nodes
    w=weights/np.sqrt(np.pi)
    theta=x+np.sin(np.outer(x,j))@a
    theta_prime=1+np.cos(np.outer(x,j))@(j*a)
    with_units=np.array([matrix_element(n)**2 for n in range(76)])
    total=w@(theta**2)
    energy_sum=s*s*(w@(theta_prime**2))
    np.testing.assert_allclose(with_units.sum(),total,rtol=2e-13)
    np.testing.assert_allclose(with_units@np.arange(len(with_units)),energy_sum,rtol=2e-13)
    for n in (1,3,5):
        basis=np.polynomial.hermite.hermval(nodes,[0.]*n+[1.])/np.sqrt(2**n*math.factorial(n))
        np.testing.assert_allclose(w@(theta*basis),matrix_element(n),atol=1e-13)
    lower=max(0.,(3*total-energy_sum)/2)
    assert lower <= with_units[1] <= total
    return {"coefficients_of_sin_x_to_sin_3x":a.tolist(),"slope_at_zero":1+j@a,
            "first_matrix_element_for_both":matrix_element(1),
            "perturbed_3_to_0_and_5_to_0_matrix_elements":[matrix_element(3),matrix_element(5)],
            "third_over_first_reduced_strength_perturbed":with_units[3]/with_units[1],
            "variance_and_energy_weighted_sum_over_omega":[total,energy_sum],
            "first_strength_interval_from_variance_and_sum":[lower,total]}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    v=calculate()
    out=HERE/"independent_results.json"
    if cli.parse_args().check:
        prev=json.loads(out.read_bytes())
        assert v.keys()==prev.keys()
        for k in v:
            np.testing.assert_allclose(v[k],prev[k],rtol=3e-12,atol=2e-13)
    else:
        out.write_text(json.dumps(v,indent=2)+"\n",encoding="utf8")
    print("3270 independent: weighted source strength and allowed third transition checked")
