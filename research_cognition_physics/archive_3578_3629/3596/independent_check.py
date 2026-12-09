import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT = "independent_results.json"

from math import exp, factorial
def compute(spec):
    freq, impedance, temp = spec["parasitic_MHz_ohm_mK"]
    h, e, kb = 6.62607015e-34, 1.602176634e-19, 1.380649e-23
    x = h*freq*1e6/(kb*temp*1e-3)
    thermal = 1/np.expm1(x)
    rho = np.pi*impedance/(h/(2*e)**2)
    emit, absorb = rho*(1+thermal),rho*thermal
    def probability(order):
        return exp(-emit-absorb)*sum(emit**(n+max(order,0))*absorb**(n+max(-order,0))/
                                      (factorial(n+max(order,0))*factorial(n+max(-order,0))) for n in range(19))
    weights=np.array([probability(j) for j in range(-5,6)])
    weights/=weights[5]
    # Separate construction: finite oscillator, thermal initial populations, charge displacement.
    cutoff=44
    a=np.diag(np.sqrt(np.arange(1,cutoff)),1)
    eigen,basis=np.linalg.eigh(a+a.T)
    unitary=(basis*np.exp(1j*np.sqrt(rho)*eigen))@basis.T
    occupation=np.exp(-x*np.arange(cutoff)); occupation/=occupation.sum()
    transfer=abs(unitary)**2*occupation[None,:]
    direct=np.array([np.diag(transfer,k=-j).sum() for j in range(-5,6)])
    direct/=direct[5]
    np.testing.assert_allclose(direct,weights,atol=1e-13)
    ratios=[probability(-n)/probability(n) for n in (1,2)]
    np.testing.assert_allclose(ratios[1],ratios[0]**2)
    return dict(orders=list(range(-5,6)),relative_to_elastic=weights.tolist(),temperature_mK=temp,
                nbar=thermal,red_blue_ratios=ratios,
                dc_voltage_spacing_microvolt=h*freq*1e6/(2*e)*1e6,probability_outside_checked_orders=1-sum(probability(j) for j in range(-5,6)))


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
