"""Check the autonomous conjugation, herald branch and conservation at finite rank."""
import argparse
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
def evolved(h, t):
    vals,vec=np.linalg.eigh(h)
    return (vec*np.exp(-1j*t*vals))@vec.conj().T
def run():
    rng=np.random.default_rng(2807)
    def herm(n):
        a=rng.normal(size=(n,n))+1j*rng.normal(size=(n,n))
        return (a+a.conj().T)/2
    hf=herm(3);clock=herm(4);r=herm(3)
    fdiag=np.diag([0.,.35,1.,1.]);z=np.diag([1.,-1.])
    W=evolved(np.kron(z,np.kron(fdiag,r)),.5)
    free=np.kron(np.eye(2),np.kron(clock,np.eye(3))+np.kron(np.eye(4),hf))
    dressed=W@free@W.conj().T
    time=.83
    net=evolved(dressed,time)
    assert np.max(abs(net-W@evolved(free,time)@W.conj().T))<1e-13
    source=np.array([1,2j,-1])/np.sqrt(6);c=np.eye(4)[:,0]
    heat=.2480507469686566
    pointer=np.array([[.5,.5-heat],[.5-heat,.5]])
    initial=np.kron(pointer,np.outer(np.kron(c,source),np.kron(c,source).conj()))
    final=net@initial@net.conj().T
    ok=np.diag([0.,0.,1.,1.]);plus=np.ones((2,2))/2
    joint=np.trace(final@np.kron(plus,np.kron(ok,np.eye(3)))).real
    cf=evolved(clock,time)@c;sf=evolved(hf,time)@source
    visibility=(sf.conj()@evolved(r,1)@sf).real
    expected=(cf.conj()@ok@cf).real*(1+(1-2*heat)*visibility)/2
    assert abs(joint-expected)<1e-14
    assert abs(np.trace((final-initial)@dressed))<1e-13
    return {"finite_control_joint":joint,"predicted_joint":float(expected)}
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--write",action="store_true")
    d=run();out=HERE/"independent_results.json"
    if ap.parse_args().write:out.write_text(json.dumps(d,indent=2)+"\n",encoding="utf8")
    else:
        for k,v in json.loads(out.read_text(encoding="utf8")).items():np.testing.assert_allclose(d[k],v,atol=1e-13)
    print("2807: independent dressed Hamiltonian and quantum-instrument reconstruction")
