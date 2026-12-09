"""Local energy minimization and held-out strains of the intact triangular material."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT = "results.json"


def compute(c):
    z, count, delta = c["ports"], c["reference_count"], c["detuning"]
    omega = np.sqrt(np.e)
    angles = np.arange(z)*2*np.pi/z
    axes = np.array([np.cos(angles), np.sin(angles)])
    def u(s):
        return omega**2 * s*s * np.exp(-s*s)
    def t(s):
        return omega*np.exp(-count*s*s/2)
    def e(total):
        return (delta-np.sqrt(delta**2+4*total))/2
    def stationary(d):
        tau_derivative = count/(2*omega)*np.exp(-(count/2-1)*d*d)/(d*d-1)
        return tau_derivative - 1/np.sqrt(delta**2+4*z*u(d))
    lo, hi = 1., 2.
    assert stationary(hi) < 0
    for _ in range(70):
        mid=(lo+hi)/2
        if stationary(mid)>0:
            lo=mid
        else:
            hi=mid
    s=(lo+hi)/2
    squared=u(s)
    gap=np.sqrt(delta**2+4*z*squared)
    uprime=2*squared*(1/s-s)
    usecond=squared*((2/s-2*s)**2-2/s**2-2)
    a=t(s)*(count**2*s*s-count)-usecond/gap
    b=2*uprime**2/gap**3
    bulk=z*t(s)+e(z*squared)
    def energy(deformation):
        lengths=s*np.linalg.norm(deformation @ axes, axis=0)
        star=np.diag([0.]+[float(delta)]*z)
        star[0,1:]=np.sqrt(u(lengths))
        star[1:,0]=star[0,1:]
        return float(np.sum(t(lengths))+np.linalg.eigvalsh(star)[0])
    response = {"area_preserving":3*s*s*a, "simple_shear":3*s*s*a/4,
                "isotropic":s*s*(6*a+36*b)}
    h=c["strain_step"]
    trials={}
    for deg in c["angles_degrees"]:
        angle=np.deg2rad(deg)
        rot=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
        for mode, expected in response.items():
            def read(x):
                if mode=="area_preserving":
                    deform=np.diag(np.exp([x,-x]))
                elif mode=="simple_shear":
                    deform=np.array([[1.,x],[0.,1.]])
                else:
                    deform=np.eye(2)*np.exp(x)
                return energy(rot@deform@rot.T)
            central=(read(h)+read(-h)-2*read(0))/h**2
            assert abs(central-expected)<1e-4
            trials[f"{mode}_{deg}deg"]={"curvature":central,
                "finite_energy_shift_plus":read(c["finite_strain"])-bulk,
                "finite_energy_shift_minus":read(-c["finite_strain"])-bulk}
    deficit=e((z-1)*u(1))-bulk
    assert deficit>0 and a>0 and b>0 and abs(stationary(s))<1e-13
    return dict(selected_spacing_in_s=s, bulk_energy_per_node=bulk,
                interior_density_in_inverse_ell_squared=1/(np.sqrt(3)*s*s),
                deficient_node_margin=deficit, energy_at_s_one=z*t(1)+e(z*u(1)),
                largest_possible_g_squared=u(1), hop_at_selected_spacing=t(s),
                derivative_at_minimum=-count*s*t(s)-uprime/gap,
                A=a,B=b,predicted_curvatures=response, strain_tests=trials,
                raw_diagonal_bulk_energy_at_optimum=z*omega+e(z*squared),
                raw_diagonal_derivative_at_optimum=-z*uprime/gap)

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
