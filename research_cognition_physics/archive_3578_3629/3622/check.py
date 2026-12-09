import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT = "results.json"

def evolution(h, initial, t):
    energy, modes = np.linalg.eigh(h)
    return modes @ (np.exp(-1j*energy*t) * (modes.conj().T @ initial))


def compute(cfg):
    j = cfg["hop"]
    gap = cfg["shape_gap"]
    g = cfg["strain_phase"]
    eye = np.eye(2)
    x = np.array([[0, 1], [1, 0]], complex)
    y = np.array([[0, -1j], [1j, 0]])
    z = np.diag([1., -1.])
    plus = np.array([1, 1])/np.sqrt(2)
    minus = z @ plus
    ground = -gap*x/2
    shape = np.kron(np.eye(4), ground)
    psi0 = np.kron([1,0,0,0], plus)
    def build(phi, single=False, tree=False):
        h = shape.copy()
        def add(a,b,amp):
            h[2*b:2*b+2,2*a:2*a+2] += j*amp
            h[2*a:2*a+2,2*b:2*b+2] += j*amp.conj().T
        add(0,1,eye)
        if not tree:
            add(0,2,eye)
        for arm, sign in ((1,1),(2,-1)):
            if tree and arm == 2:
                continue
            fraction = (1 if arm==1 else 0) if single else 0.5
            angle = sign*(phi/2 + fraction*g*np.diag(z))
            add(arm,3,np.diag(np.exp(1j*angle)))
        return h
    phases = cfg["bias_radians"] + [np.pi, np.pi + cfg["bias_error"]]
    rows = []
    for phi in phases:
        for single, tree in ((False,False),(True,False),(False,True)):
            h = build(phi,single,tree)
            exact = not single and not tree and (phi == 0 or phi == np.pi)
            if exact:
                parity = 1 if phi == 0 else -1
                mirror = np.eye(4)[[0,2,1,3]]
                mirror[3,3] = parity
                symmetry = np.kron(mirror,x)
                np.testing.assert_allclose(h @ symmetry,symmetry @ h,atol=1e-12)
                # Ordered basis: source+, even arm+, receiver with selected X, odd arm-.
                receiver_spin = plus if parity==1 else minus
                even = np.array([0,1,1,0])/np.sqrt(2)
                odd = np.array([0,1,-1,0])/np.sqrt(2)
                columns = np.column_stack([psi0,np.kron(even,plus),np.kron([0,0,0,1],receiver_spin),np.kron(odd,minus)])
                red = np.diag([-gap/2,-gap/2,-parity*gap/2,gap/2]).astype(complex)
                red[1,0] = np.sqrt(2)*j
                red[2,1] = np.sqrt(2)*j*(np.cos(g/2) if parity==1 else -np.sin(g/2))
                red[2,3] = 1j*np.sqrt(2)*j*(np.sin(g/2) if parity==1 else np.cos(g/2))
                red += np.tril(red,-1).conj().T + np.triu(red,1).conj().T
                np.testing.assert_allclose(h @ columns,columns @ red,atol=1e-12)
            for t in cfg["times"]:
                psi = evolution(h,psi0,t)
                receiver = psi[-2:]
                received = np.vdot(receiver,receiver).real
                excited = abs(np.vdot(minus,receiver))**2
                population = sum(abs(np.vdot(minus,part))**2 for part in psi.reshape(4,2))
                interaction = np.vdot(psi,(h-shape)@psi).real
                np.testing.assert_allclose(interaction+gap*population,0,atol=2e-12)
                if exact:
                    np.testing.assert_allclose(psi,columns@evolution(red,[1,0,0,0],t),atol=2e-12)
                    np.testing.assert_allclose(excited,0 if parity==1 else received,atol=2e-12)
                if phi > np.pi and not tree and not single:
                    assert received-excited <= 8*j**2*t**2*np.sin(cfg["bias_error"]/4)**2+1e-14
                rows.append(dict(phi=phi,shape_on_one_edge=int(single),tree=int(tree),t=t,arrives=received,
                                 arrives_excited=excited,conditional_excited=excited/received,
                                 delivered_y=np.vdot(receiver,y@receiver).real/received,
                                 all_shape_energy_gain=gap*population,exchange_energy=interaction))
    short = []
    t = cfg["short_window"]
    for single in (False,True):
        out = evolution(build(np.pi,single),psi0,t)[-2:]
        arrival = np.vdot(out,out).real
        ratio = abs(np.vdot(minus,out))**2/arrival
        leading = j**4*np.sin(g/2)**2
        expected = np.cos(g/2)**2 if single else 1.
        np.testing.assert_allclose([arrival/t**4,ratio],[leading,expected],rtol=8e-4)
        short.append(dict(one_edge=int(single),time=t,arrival_over_t4=arrival/t**4,
                          predicted_limit=leading,excitation_fraction=ratio,predicted_fraction=expected))
    return dict(readouts=rows,short_window=short)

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
