import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT = "independent_results.json"

def speed_table(temp, energies):
    j = np.arange(len(energies))
    weight = (2*j+1)*np.where(j%2,3,1)*np.exp(-energies/temp)
    p = weight/weight.sum()
    quantities = []
    means = []
    for odd in (0,1):
        mask = j%2 == odd
        local = p[mask]/p[mask].sum()
        q = energies[mask]/temp
        means.append(local@q)
        quantities.append(local@(q-local@q)**2)
    frac = p[j%2==1].sum()
    frozen_local = (1-frac)*quantities[0] + frac*quantities[1]
    variance = p @ ((energies-p@energies)/temp)**2
    np.testing.assert_allclose(variance,
            frozen_local+frac*(1-frac)*(means[1]-means[0])**2,atol=1e-12)
    def speed(crot):
        return np.sqrt(8.31446261815324*temp/.00201588*(1+1/(1.5+crot)))
    return dict(fraction_eq_odd=frac, all_equilibrated=speed(variance),
                eq_fractions_held=speed(frozen_local),
                normal_fractions_held=speed(.25*quantities[0]+.75*quantities[1]),
                all_rotation_frozen=speed(0.))


def intercept(p,v,degree):
    matrix=np.vander(p,degree+1,increasing=True)
    weights=np.linalg.pinv(matrix)[0]
    return np.sqrt(weights @ v**2), weights


def compute(cfg):
    e = 1.43877687750*np.array(cfg["wavenumbers_cm"])
    rows = []
    for temp, pressure, measured in cfg["lab"]:
        v=np.array(measured);p=np.array(pressure)
        linear,weights=intercept(p,v,1)
        quad,_=intercept(p,v,2)
        syswidth = np.array([.5,.50,.51]) if temp<300 else np.array([.51,.50,.51])
        width = np.sum(abs(weights)*(2*v*syswidth+syswidth**2))
        band = np.sqrt([linear**2-width,linear**2+width])
        predictions = speed_table(temp,e)
        rows.append(dict(temp=temp, **predictions,linear_intercept=linear,
                         quadratic_intercept=quad,one_tabulated_width_linear_interval=band.tolist(),
                         residual_m_s=predictions["normal_fractions_held"]-linear))
    return {"temperature_windows":rows,"cold_readout":speed_table(60.,e)}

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
    result = compute({"wavenumbers_cm":[0,118.48684,354.3733,705.5189,1168.7982,1740.1895,2414.898,3187.472,4051.943,5001.963,6030.921,7132.066,8298.6,9523.794,10801.008,12123.83,13485.99],"lab":[[273.139,[1.01,2,3.01],[1268.74,1277.48,1286.28]],[323.151,[1.01,2.01,3],[1374.98,1383.17,1391.33]]]})
    output = HERE / OUTPUT
    if "--check" in sys.argv:
        compare(result, json.loads(output.read_bytes()))
    else:
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
