"""Microphysical routing, finite-duration joint driving, and a coarse band readout."""
import argparse
import json
from pathlib import Path
import numpy as np


def exponent(h,t):
    w,v=np.linalg.eigh(h)
    return (v*np.exp(-1j*t*w))@v.conj().T


def edge(a,b):
    h=np.zeros((8,8))
    for z in range(8):
        if ((z>>a)^(z>>b))&1:
            h[z^((1<<a)|(1<<b)),z]=1
    return h


def finite_pointer_leakage(n,length,a,shift):
    x=(np.arange(n)-n//2)*length/n
    packet=np.where(abs(x)<a,(1-(x/a)**2)**2,0.)
    packet/=np.linalg.norm(packet)
    momentum=2*np.pi*np.fft.fftfreq(n,d=length/n)
    after=np.fft.ifft(np.exp(-1j*shift*momentum)*np.fft.fft(packet))
    return float(np.sum(abs(after[x<0])**2))


def pure_choi(k):
    v=k.reshape(-1)/np.linalg.norm(k)
    return np.outer(v,v.conj())


def run(spec):
    t1,t2=spec["native_edge_angles"]
    h1,h2=edge(0,1),edge(1,2)
    seq=exponent(h2,t2)@exponent(h1,t1)
    together=exponent(t1*h1+t2*h2,1)
    assert abs(seq[4,1])>0 and abs(together[4,1])>0
    assert np.linalg.norm(seq[:,7]-np.eye(8)[:,7])<1e-14
    assert np.linalg.norm(together[:,7]-np.eye(8)[:,7])<1e-14
    assert abs(abs(seq[4,1])**2-abs(together[4,1])**2)>1e-3
    eye=np.eye(2,dtype=complex)
    x=np.array([[0,1],[1,0]])
    y=np.array([[0,-1j],[1j,0]])
    v=exponent(-y,spec["known_reference"])
    plus=np.concatenate([eye,eye],axis=1)/np.sqrt(2)
    phase=np.diag([1,1,1j,1j])
    r0=np.linalg.norm(eye+v,ord="fro")/np.sqrt(2)
    shared_time=np.pi/(4*r0)
    T,a=spec["pointer_coupling_time"],spec["pointer_half_width"]
    rows=[]
    for theta in spec["angles"]:
        u=exponent(-x,theta)
        b=u+v
        h=np.block([[0*eye,b.conj().T],[b,0*eye]])
        eigs,basis=np.linalg.eigh(h)
        r=eigs[-1]
        assert np.allclose(h@h,r*r*np.eye(4),atol=1e-14,rtol=0)
        assert T*r>a
        # A spectral decomposition computes exact untranslated/translated pointer branches.
        positive=basis[:,eigs>0]@basis[:,eigs>0].conj().T
        assert np.allclose(positive,(np.eye(4)+h/r)/2,atol=2e-14,rtol=0)
        k=plus@positive[:,:2]
        parent=b/r
        # Pull the fixed smoothable side-phase plate back through the two translations.
        # A grid in the initial support is sufficient because the analytic margin is uniform.
        initial_x=np.linspace(-a,a,501)
        mass=(1-(initial_x/a)**2)**4
        returned=[]
        for lam in eigs:
            phases=np.sign(initial_x+T*lam)
            assert np.all(phases==np.sign(lam))
            returned.append(float(mass@phases/mass.sum()))
        echo=(basis*np.array(returned))@basis.conj().T
        assert np.linalg.norm(echo[2:,:2]-parent)<2e-14
        assert np.linalg.norm(echo[:2,:2])<2e-14
        target=(eye+parent)
        target/=np.linalg.norm(target,ord="fro")/np.sqrt(2)
        p=float(np.trace(k.conj().T@k).real/2)
        assert abs(p-(1+np.trace(parent).real/2)/4)<2e-14
        assert np.linalg.norm(k.conj().T@k-p*eye)<2e-14
        assert np.linalg.norm(pure_choi(k)-pure_choi(target))<2e-14
        finite=plus@phase@exponent(h,shared_time)[:,:2]
        dist=np.linalg.norm(pure_choi(finite)-pure_choi(target),ord="nuc")/2
        assert (dist<2e-14) if theta==0 else (dist>1e-6)
        # Explicit compact support gives exact sign separation; compare finite cyclic momenta.
        leaks=[finite_pointer_leakage(n,spec["periodic_pointer_length"],a,r*T)
               for n in spec["finite_pointer_sizes"]]
        assert all(0<val<.1 for val in leaks)
        rows.append({"theta":theta,"ideal_two_flags":round(p,10),
                     "fixed_contact_normalised_choi_gap":round(float(dist),10),
                     "joint_pointer_wrong_half_finite_samples":[round(k,14) for k in leaks],
                     "continuum_sign_margin":round(float(r*T-a),10)})
    return {"round":2712,"ordered_and_simultaneous_occupation_4":[round(float(abs(m[4,1])**2),10)
               for m in [seq,together]],"fully_occupied_fixed":True,
            "continuum_pointer_finite_momentum_second_moment":round(3/a**2,10),
            "clean_pointer_echo_checked":True,
            "tests":rows}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    home_dir=Path(__file__).resolve().parent
    report=run(json.loads((home_dir/"inputs.json").read_text(encoding="utf-8")))
    target=home_dir/"results.json"
    if args.check:
        assert report==json.loads(target.read_text(encoding="utf-8"))
    else:
        target.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print("2712 microphysical and sign-read tests passed")
