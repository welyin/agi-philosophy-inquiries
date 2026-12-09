import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT = "results.json"

def operators(gaps, split):
    # Level order is ground, gap 1, gap 2a, gap 2b, gap 3.
    def force(v):
        mat = np.zeros((5,5))
        mat[1:,0] = mat[0,1:] = v
        return mat
    x = force([0, gaps[1], 0, 0])
    y = force([gaps[0]/np.sqrt(2), 0, 0, gaps[3]/np.sqrt(2)] if split
              else [0,0,gaps[2],0])
    return x,y


def compute(cfg):
    gaps = np.array(cfg["gaps"],dtype=float)
    hm = np.diag(np.r_[0.,gaps])
    omega = cfg["bare_frequency"]
    rows = []
    for split in (False,True):
        fx,fy = operators(gaps,split)
        for angle in cfg["probe_angles"]:
            f = np.cos(angle)*fx + np.sin(angle)*fy
            weights = f[1:,0]**2
            susceptibility = np.sum(2*weights/gaps)
            metric = np.sum(weights/gaps**2)
            inertia = np.sum(2*weights/gaps**3)
            response = np.sum(2*weights*gaps/(gaps**2-omega**2))
            assert susceptibility*inertia >= 4*metric**2-1e-13
            energies, states = np.linalg.eigh(hm + cfg["static_step"]*f)
            static = -2*energies[0]/cfg["static_step"]**2
            distance = (1-abs(states[0,0])**2)/cfg["static_step"]**2
            np.testing.assert_allclose([static,distance],[susceptibility,metric],rtol=2e-6)
            runs = []
            for mass in cfg["bare_masses"]:
                spectra = []
                for size in cfg["oscillator_cutoffs"]:
                    a = np.diag(np.sqrt(np.arange(1,size)),1)
                    h = (np.kron(omega*(a.T@a),np.eye(5))+np.kron(np.eye(size),hm)
                         +np.kron((a+a.T)/np.sqrt(2*mass*omega),f))
                    values, basis = np.linalg.eigh(h)
                    # The first excitation is on the mechanical branch in the stated window.
                    mech = np.kron(a+a.T,np.eye(5))
                    strength = abs(np.vdot(basis[:,1],mech@basis[:,0]))**2
                    assert strength > .95
                    spectra.append(values[1]-values[0])
                np.testing.assert_allclose(spectra[0],spectra[1],rtol=0,atol=2e-11)
                shift = omega-spectra[-1]
                forecast = response/(2*mass*omega)
                runs.append(dict(bare_mass=mass,mechanical_frequency=spectra[-1],
                                 observed_shift=shift,perturbative_shift=forecast,
                                 clamped_static_only_shift=susceptibility/(2*mass*omega),
                                 relative_error=abs(forecast/shift-1),transition_strength=strength))
            assert runs[1]["relative_error"] < runs[0]["relative_error"] < .03
            rows.append(dict(split=int(split),angle=angle,static_force_response=susceptibility,
                             fidelity_metric=metric,added_mass=inertia,finite_frequency_response=response,
                             readouts=runs))
    return dict(samples=rows)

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
