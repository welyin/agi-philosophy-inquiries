import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT = "results.json"

def compute(cfg):
    G,c=cfg["G_SI"],cfg["c_SI"]
    a,b=cfg["shell_radii_m"]; radii=np.array(cfg["pickup_radii_m"]); L=cfg["inner_L"]
    inner_Q,inner_mass=cfg["charge_and_mass"]
    scale=2*G/c**2
    def inverse_cube(values,rad):
        return np.maximum(values,rad)**-3
    def clock_read(mismatch):
        omega=scale*L*(inverse_cube(radii,a)-(1+mismatch)*inverse_cube(radii,b))
        # Add the same unknown signed rotation in equivalent angular-frequency units.
        read=cfg["odd_platform_rotation_for_test"]-omega
        outer_diff=read[-1]-read[-2]
        return dict(drag=omega.tolist(), return_time_half_difference_static_platform=(-
                    4*np.pi*radii**2*omega/c**2).tolist(),outside_difference=outer_diff,
                    center_exterior=read[-1]-read[0],intermediate_exterior=read[-1]-read[1])
    shared=clock_read(0)
    ratio=shared["intermediate_exterior"]/shared["center_exterior"]
    expected=(radii[1]**-3-b**-3)/(a**-3-b**-3)
    np.testing.assert_allclose(ratio,expected,rtol=1e-10)
    assert shared["outside_difference"]==0
    # At the equator directly integrate angular-momentum current of thin rotating shells.
    mu,wm=np.polynomial.legendre.leggauss(110)
    phi=2*np.pi*(np.arange(360)+0.5)/360
    x=np.sqrt(1-mu[:,None]**2)*np.cos(phi)[None,:]
    def direct(r,R,Lshell):
        distance=np.sqrt(r*r+R*R-2*r*R*x)
        # Integral of j_y/|x-x'| from dM=M dOmega/(4pi), M*Omega*R=3L/(2R).
        potential=(3*Lshell/(2*R))*np.sum(wm[:,None]*x/distance)/(2*len(phi))
        return (4*G/c**2)*potential/r
    computed=[direct(r,a,L)+direct(r,b,-L) for r in radii]
    np.testing.assert_allclose(computed,shared["drag"],rtol=5e-10,atol=1e-37)
    width=cfg["fractional_half_thickness"]
    def invmin(r,R): return max(r,R*(1+width))**-3
    def invmax(r,R): return max(r,R*(1-width))**-3
    nmin=invmin(radii[1],a)-invmax(radii[1],b)
    nmax=invmax(radii[1],a)-invmin(radii[1],b)
    dmin=invmin(radii[0],a)-invmax(radii[0],b)
    dmax=invmax(radii[0],a)-invmin(radii[0],b)
    assert dmin>0 and nmin>0
    return dict(shape_ratio=ratio,finite_thickness_ratio_bounds=[nmin/dmax,nmax/dmin],
                magnetic_dipole_A_m2=inner_Q*L/(2*inner_mass),angular_rate_prefactor=scale,
                common=shared,direct_mass_current_drag=[v if abs(v)>1e-37 else 0. for v in computed],unequal=clock_read(cfg["outer_relative_excess"]))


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
        np.testing.assert_allclose(actual, saved, rtol=2e-7, atol=1e-53)


if __name__ == "__main__":
    result = compute(json.loads((HERE / "inputs.json").read_bytes()))
    output = HERE / OUTPUT
    if "--check" in sys.argv:
        compare(result, json.loads(output.read_bytes()))
    else:
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
