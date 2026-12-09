import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT = "results.json"

def ring(cfg, phi):
    h = np.diag(cfg["onsite"]).astype(complex)
    for (a,b), amp, f in zip([(0,1),(1,2),(2,0)],cfg["bond"],[phi,0.,0.]):
        h[a,b] = amp*np.exp(1j*f)
        h[b,a] = h[a,b].conjugate()
    return h


def at_time(h, t, state):
    energy, modes = np.linalg.eigh(h)
    return modes @ (np.exp(-1j*t*energy)*(modes.conj().T @ state))


def pointer_response(h, state, read, push, cfg, t, d):
    g = cfg["probe_coupling"]
    x = np.array([[0,1],[1,0]])
    y = np.array([[0,-1j],[1j,0]])
    z = np.diag([1,-1])
    bare = -cfg["probe_frequency"]*np.kron(x,np.eye(3))/2
    loaded = np.kron(np.eye(2),h+d*push)+g*np.kron(z,read)
    full = bare+loaded
    source = np.kron(np.ones(2)/np.sqrt(2),state)
    final = at_time(full,t,source)
    energy_change = lambda op: (np.vdot(final,op@final)-np.vdot(source,op@source)).real
    gain = energy_change(bare)
    np.testing.assert_allclose(gain+energy_change(loaded),0.,atol=2e-13)
    return np.vdot(final,np.kron(y,np.eye(3))@final).real, gain


def compute(cfg):
    projectors = [np.diag(row) for row in np.eye(3)]
    tune = np.zeros((3,3)); tune[1,2] = tune[2,1] = 1
    rows = []
    for sign in (1,-1):
        phi = sign*cfg["phase"]
        h = ring(cfg,phi)
        energies, modes = np.linalg.eigh(h)
        state = modes[:,0]
        gaps = energies[1:]-energies[0]
        lo, hi = gaps
        currents = [2*(state[a].conj()*h[a,b]*state[b]).imag for a,b in [(0,1),(1,2),(2,0)]]
        j = currents[0]
        np.testing.assert_allclose(currents,j,atol=1e-14)
        j_from_local_rules = 2*np.prod(cfg["bond"])*np.sin(phi)/np.prod(gaps)
        eps = 1.e-5
        j_from_spectrum = -(np.linalg.eigvalsh(ring(cfg,phi+eps))[0]
                            -np.linalg.eigvalsh(ring(cfg,phi-eps))[0])/(2*eps)
        np.testing.assert_allclose([j_from_local_rules,j_from_spectrum],j,atol=2e-10)
        v = np.array([-(modes[:,1:].conj().T @ (o@state))/gaps
                      for o in [*projectors[:2],tune]]).T
        gram = v.conj().T @ v
        g = gram.real
        b = gram.imag[[1,2,0],[2,0,1]]
        assert np.linalg.eigvalsh(g)[0]>0.01
        np.testing.assert_allclose(b @ g @ b,np.linalg.det(g),atol=1.e-14)
        np.testing.assert_allclose(2*b[2],-j*sum(gaps)/np.prod(gaps)**2,atol=1.e-12)
        d = cfg["detuning"]
        omega = cfg["probe_frequency"]
        windows = []
        for t in cfg["windows"]:
            rate_pred = 2*j/(lo-hi)*(np.sin(lo*t)/lo-np.sin(hi*t)/hi)
            kernel = (np.cos(omega*t)-np.cos(gaps*t))/(gaps*gaps-omega*omega)
            pointer_pred = 2*j/(lo-hi)*(kernel[0]-kernel[1])
            pair_outputs = []
            for a,bsite in [(0,1),(1,2),(2,0)]:
                actual_rate = actual_pointer = 0.
                for read,push,order in [(projectors[a],projectors[bsite],1),
                                        (projectors[bsite],projectors[a],-1)]:
                    def rate(delta):
                        s = at_time(h+delta*push,t,state)
                        return np.vdot(s,read@s).real
                    actual_rate += order*(rate(d)-rate(-d))/(2*d)
                    plus,gain = pointer_response(h,state,read,push,cfg,t,d)
                    minus,_ = pointer_response(h,state,read,push,cfg,t,-d)
                    actual_pointer += order*(plus-minus)/(4*d*cfg["probe_coupling"])
                bound = 2*(np.sinh(2*d*t)-2*d*t)/d
                assert abs(actual_rate-rate_pred)<bound
                probe = cfg["probe_coupling"]
                mixed_bound = (np.sinh(2*t*d)*np.sinh(2*t*probe)/(d*probe)-4*t*t)
                assert abs(actual_pointer-pointer_pred)<mixed_bound
                pair_outputs.append(dict(rate=actual_rate,pointer=actual_pointer,
                                         last_order_positive_bias_probe_gain=gain))
            windows.append(dict(time=t,rate_prediction=rate_pred,pointer_prediction=pointer_pred,
                                central_rate_error_bound=bound, pointer_error_bound=mixed_bound,pairs=pair_outputs))
        rows.append(dict(orientation=sign,level_gaps=gaps.tolist(),current=j,
                         current_from_static_spectrum=j_from_spectrum,
                         signed_geometric_response=2*gram[0,1].imag,
                         metric_eigenvalues=np.linalg.eigvalsh(g).tolist(),windows=windows))
    return {"orientations":rows}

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
