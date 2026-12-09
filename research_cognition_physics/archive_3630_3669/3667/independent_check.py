import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT = "results.json"

def cycle(a,b,end_ratio,route,steps,phase,ramp):
    h0=np.log(b/a)
    def zfactor(fraction):
        R=1+(end_ratio-1)*fraction
        if route=="outer":
            aa,bb=a,np.sqrt(a*a+R*(b*b-a*a))
        elif route=="gap":
            aa=(R*(a+b)-(b-a))/2
            bb=aa+(b-a)
        else:
            aa,bb=a*np.sqrt(R),b*np.sqrt(R)
        return np.log(bb/aa)/h0

    # Finite ramps, followed by the same terminal geometry in each run.
    fractions=np.sin(np.pi*(np.arange(steps)+.5)/(2*steps))**2
    profile=[(f,ramp/steps) for f in fractions]+[(1.,phase)]+[(f,ramp/steps) for f in fractions[::-1]]
    cov=np.eye(2)/2
    metric=np.eye(2)
    work=0.
    for f,dt in profile+[(0.,0.)]:
        z=zfactor(f)
        new=np.diag([1/z,z])
        work+=np.trace((new-metric)@cov)/2
        Rmat=np.array([[np.cos(dt),z*np.sin(dt)],[-np.sin(dt)/z,np.cos(dt)]])
        cov=Rmat@cov@Rmat.T
        metric=new
    photons=np.trace(cov)/2-.5
    assert abs(np.linalg.det(cov)-.25)<1e-11 and abs(photons-work)<1e-11
    z=zfactor(1.)
    return dict(final_occupation=photons, supplied_work_per_photon_energy=work,
                rapid_switch_limit=(z-1/z)**2*np.sin(phase)**2/4,
                dimensionless_impedance=z)


def compute(inputs):
    a,b=np.array(inputs["metrology"]["inner_and_outer_bore"][inputs["source_serial"]])/2
    radii=np.linspace(a,b,8193)
    # Evaluate magnetic energy by direct integration of the Ampere field.
    integrand=1/radii
    h=np.sum((integrand[1:]+integrand[:-1])*.5*np.diff(radii))
    ohm=inputs["vacuum_impedance_ohm"]/(2*np.pi)*h
    assert abs(ohm-50.06703)<1e-5
    points,weights=np.polynomial.legendre.leggauss(50)
    z=(points+1)/2
    mask=(5-6*np.cos(2*np.pi*z)+np.cos(4*np.pi*z))/12
    forces=[n*np.sum(weights*.5*mask*(np.cos(np.pi*n*z)**2-np.sin(np.pi*n*z)**2)) for n in (1,2,3)]
    assert abs(forces[1]/forces[0]+1/3)<1e-12 and abs(forces[2])<1e-12
    out={}
    for route in ("outer","gap","similar"):
        out[route]=cycle(a,b,inputs["area_ratio"],route,240,np.pi/2,.12)
        rapid=cycle(a,b,inputs["area_ratio"],route,80,np.pi/2,1.e-5)
        assert abs(rapid["final_occupation"]-rapid["rapid_switch_limit"])<1e-9
    assert out["gap"]["final_occupation"]>out["outer"]["final_occupation"]>1e-3
    assert abs(out["similar"]["final_occupation"])<1e-11
    return dict(integrated_ohm=ohm, normalized_three_forces=forces,closed_cycle=out)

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
    OUTPUT = "independent_results.json"
    result = compute(json.loads((HERE / "inputs.json").read_bytes()))
    output = HERE / OUTPUT
    if "--check" in sys.argv:
        compare(result, json.loads(output.read_bytes()))
    else:
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
