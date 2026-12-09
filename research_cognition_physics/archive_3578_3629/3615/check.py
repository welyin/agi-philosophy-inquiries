import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT = "results.json"

def compute(cfg):
    N=cfg["clock_top"]; sites=cfg["bonds"]+1;c=np.cos(cfg["arc_halfwidth"])
    levels=np.arange(N+1);J=cfg["link_strength"]
    empty=np.zeros((sites,sites))
    for k in range(sites-1):
        empty[k,k+1]=empty[k+1,k]=J*np.sqrt((k+1)*(sites-1-k))
    t=np.pi/(2*J); times=[t-d for d in cfg["read_early"]]
    cases=[]
    for angles,weights in [(np.array([-1,1])*np.arccos(.75),[.5,.5]),(np.array([0,np.pi]),[.875,.125])]:
        phase=np.exp(-1j*np.outer(levels,angles))
        gram=(phase*weights)@phase.conj().T
        g=gram[:,0]
        def moment(j):return g[j] if j>=0 else g[-j].conj()
        local=np.array([[(moment(i-j+1)+moment(i-j-1))/2-c*moment(i-j)
                         for j in range(N)] for i in range(N)])
        endpoints=[]
        for when in times:
            amp=np.zeros_like(phase)
            for n in levels:
                for b,angle in enumerate(angles):
                    H=empty.astype(complex)
                    H[3,2]*=phase[n,b]; H[2,3]=H[3,2].conjugate()
                    eig,v=np.linalg.eigh(H)
                    amp[n,b]=np.sum(v[-1]*np.exp(-1j*eig*when)*v[0].conj())
            success=np.sin(J*when)**(2*(sites-1))
            np.testing.assert_allclose(abs(amp)**2,success)
            conditional=(amp*weights)@amp.conj().T/success
            np.testing.assert_allclose(conditional,gram,atol=2e-13)
            endpoints.append(success)
        cases.append(dict(real_moments=g.real.tolist(),localizing_eigenvalues=np.linalg.eigvalsh(local).tolist(),
                          endpoint_success=endpoints,clock_gram_min=np.linalg.eigvalsh(gram).min(),
                          arc_witness=g[2].real-2*(1+c)*g[1].real+2*c+1))
    bound=cases[1]["arc_witness"]/(1+2*(1+c))
    return dict(cases=cases,first_harmonic_compatible_second_range=[2*.75**2-1,2*(1+c)*.75-2*c-1],
                minimum_some_harmonic_complex_error=bound,minimum_some_trace_distance=bound/2)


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
