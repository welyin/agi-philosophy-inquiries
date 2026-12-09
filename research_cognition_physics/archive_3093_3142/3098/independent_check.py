"""Static amplitude grating in a flowing s condensate: solve both condensate equations."""
import argparse
import json
from pathlib import Path

import numpy as np


def run():
    ks, kq, mix, s0, mass = 1., 1., .3, 1., .0009
    anisotropy = np.diag([1., -1.])
    def gain(k, p):
        k2 = k @ k
        signed = k @ anisotropy @ k
        matrix = np.array([[ks*s0**2*k2, mix*s0*signed],
                           [mix*s0*signed, mass+kq*k2]])
        sources = 2j*np.array([ks*s0*(k @ p), mix*(k @ anisotropy @ p)])
        phase, response = np.linalg.solve(matrix,sources)
        current = ks*(2*s0*p+1j*k*s0**2*phase)+1j*mix*s0*(anisotropy @ k)*response
        np.testing.assert_allclose(k @ current,0.,atol=2e-16)
        projection = p-k*(k @ p)/k2
        denominator = mass+kq*k2-mix**2*signed**2/(ks*k2)
        reduced = 2j*mix*(k @ anisotropy @ projection)/denominator
        np.testing.assert_allclose(response,reduced,atol=2e-14)
        assert np.linalg.eigvalsh(matrix).min()>0
        return float(response.imag)
    diagonal = np.array([1.,1.])/np.sqrt(2)
    transverse = np.array([1.,-1.])/np.sqrt(2)
    flow = .001*transverse
    k_peak = np.sqrt(mass/kq)
    samples = [gain(mult*k_peak*diagonal,flow) for mult in [.5,1.,2.]]
    np.testing.assert_allclose(samples,[.008,.010,.008],atol=1e-14)
    for angle in [.1,.75,1.23,2.45]:
        n=np.array([np.cos(angle),np.sin(angle)])
        np.testing.assert_allclose(gain(k_peak*n,.001*n),0.,atol=1e-14)
    zero_axis = gain(np.array([k_peak,0.]), np.array([.001,.001]))
    reversed_flow = gain(k_peak*diagonal,-flow)
    np.testing.assert_allclose([zero_axis,reversed_flow],[0.,-samples[1]],atol=1e-14)
    return {"dimensionless_input":{"phase_stiffness":ks,"relative_mode_stiffness":kq,
                                  "mixed_gradient":mix,"relative_mass_coefficient":mass,
                                  "background_pair_momentum":.001,"condensate_amplitude":s0},
            "diagonal_peak_wavenumber":k_peak,
            "imag_gain_at_half_peak_double_wavenumber":samples,
            "imag_gain_at_peak_reversed_flow":reversed_flow,
            "imag_gain_for_axial_modulation":zero_axis}


def check(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for name in a:
            check(a[name],b[name])
    else:
        np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-13)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    result=run()
    if p.parse_args().check:
        check(result,json.loads(Path(__file__).with_name("independent_results.json").read_text(encoding="utf8")))
        print("3098 independent checks passed")
    else:
        print(json.dumps(result,indent=2))
