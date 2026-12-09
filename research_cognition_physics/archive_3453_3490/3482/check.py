"""Two-channel lattice scattering, a finite traveling work store, and actual integrated gate clocks."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def roots(energies, total, hop):
    c=1-(total-energies)/(2*hop)
    return np.array([u+1j*math.sqrt(max(0.,1-u*u)) if abs(u)<=1 else
                     1/(u+np.sign(u)*math.sqrt(u*u-1)) for u in c])


def scatter(electric, exchange, cfg, k, incoming, order):
    hop=cfg["hop"]
    count=cfg["intermediate_sites"]
    energies,v=np.linalg.eigh(electric+exchange)
    left,right=.5*energies,energies
    kinetic=2*hop*(1-math.cos(k))
    total=kinetic+left[incoming]
    zl,zr=roots(left,total,hop),roots(right,total,hop)
    mid=electric+.5*exchange if order=="electric" else .5*electric+exchange
    hs=[.5*(electric+exchange)]+[mid]*count+[electric+exchange]
    eye=np.eye(2)
    mat=np.kron(np.diag(np.full(len(hs)-1,hop),1)+np.diag(np.full(len(hs)-1,hop),-1),eye).astype(complex)
    for i,h in enumerate(hs):
        mat[2*i:2*i+2,2*i:2*i+2]+=(total-2*hop)*eye-h
    mat[:2,:2]+=hop*(v*zl)@v.T
    mat[-2:,-2:]+=hop*(v*zr)@v.T
    src=np.zeros(2*len(hs),complex)
    src[:2]=hop*(zl[incoming]-1/zl[incoming])*v[:,incoming]
    psi=np.linalg.solve(mat,src)
    reflection=v.T@psi[:2]
    reflection[incoming]-=1
    rr=zl.imag*abs(reflection)**2/zl[incoming].imag
    tr=zr.imag*abs(v.T@psi[-2:])**2/zl[incoming].imag
    assert abs(sum(tr+rr)-1)<3e-12
    material=float(rr@left+tr@right-left[incoming])
    work=float(rr@(total-left)+tr@(total-right)-kinetic)
    assert abs(material+work)<1e-11
    return dict(k=k, incident=incoming, order=order, total_energy=total, reflected=rr.tolist(),
                transmitted=tr.tolist(), matter_gain=material, work_store_gain=work)


def packet(electric, exchange, cfg, half, order):
    x=np.arange(-half,half+1)
    count=cfg["intermediate_sites"]
    low=.5+.5*(x>=0)
    high=.5+.5*(x>=count)
    le,lp=(low,high) if order=="electric" else (high,low)
    hop=cfg["hop"]
    kinetic=hop*(2*np.eye(len(x))-np.eye(len(x),k=1)-np.eye(len(x),k=-1))
    mat=np.kron(kinetic,np.eye(2))+np.kron(np.diag(le),electric)+np.kron(np.diag(lp),exchange)
    spectrum,v=np.linalg.eigh(mat)
    t=cfg["elapsed"]
    packet=np.exp(-(x-cfg["packet_center"])**2/(4*cfg["packet_sigma"]**2)+1j*x*cfg["packet_k"])
    packet/=np.linalg.norm(packet)
    initial=np.kron(packet[:,None],np.eye(2))
    coeff=v.T@initial
    out=(v@(np.exp(-1j*t*spectrum)[:,None]*coeff)).reshape(len(x),2,2)
    blocks=out[x>=count]
    success=sum(b.conj().T@b for b in blocks)
    choi_rows=out.reshape(len(x),4)/math.sqrt(2)
    choi=choi_rows.T@choi_rows.conj()
    assert abs(np.trace(choi)-1)<1e-12
    assert np.max(abs(np.trace(choi.reshape(2,2,2,2),axis1=0,axis2=2)-np.eye(2)/2))<1e-12
    energy=lambda u,h: float(np.trace(u.conj().T@(h@u)).real/2)
    hsource=np.kron(kinetic,np.eye(2))
    dk=energy(out.reshape(-1,2),hsource)-energy(initial,hsource)
    dm=energy(out.reshape(-1,2),mat-hsource)-energy(initial,mat-hsource)
    assert abs(dk+dm)<2e-12
    dif=spectrum[:,None]-spectrum[None,:]
    integral=t*np.exp(.5j*dif*t)*np.sinc(dif*t/(2*np.pi))
    clocks=[]
    for local in (le,lp):
        weight=np.repeat(local,2)
        read=coeff.conj().T@((v.T@(weight[:,None]*v))*integral)@coeff
        avg=float(np.trace(read).real/2)
        if half==cfg["half_lengths"][0] and order=="electric":
            # A coherent infinitesimal ancilla-energy shift on the actual reference.
            values=[]
            for eta in (-cfg["clock_probe_step"],cfg["clock_probe_step"]):
                ep,vp=np.linalg.eigh(mat+eta*np.diag(weight))
                shifted=vp@(np.exp(-1j*ep*t)[:,None]*(vp.T@initial))
                values.append(np.angle(np.trace(out.reshape(-1,2).conj().T@shifted)/2))
            assert abs(avg+(values[1]-values[0])/(2*cfg["clock_probe_step"]))<1e-5
        clocks.append(dict(mean=avg, range_for_unknown=np.linalg.eigvalsh(read).tolist()))
    return dict(half_length=half, order=order, landed=np.trace(success).real/2,
                unknown_landing_range=np.linalg.eigvalsh(success).tolist(),
                intermediate_probability=float(np.sum(abs(out[(x>=0)&(x<count)])**2)/2),
                choi_purity=float(np.trace(choi@choi).real), upper_fidelity_any_unitary=float(np.linalg.eigvalsh(choi)[-1]),
                electric_clock=clocks[0], exchange_clock=clocks[1], work_store_gain=dk, material_gain=dm)


def calc():
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    base=json.loads((HERE/cfg["bare"]).read_bytes())
    old=json.loads((HERE/cfg["color"]).read_bytes())
    electric=np.array(old["C2"])*base["electric_energy_per_casimir"]
    exchange=np.array(old["swap"])*base["exchange_energy"]
    electric=(electric+electric.T)/2
    rows=[scatter(electric,exchange,cfg,k,i,order) for k in cfg["incoming_k"]
          for i in (0,1) for order in ("electric","exchange")]
    finite=[packet(electric,exchange,cfg,half,order) for half in cfg["half_lengths"]
            for order in ("electric","exchange")]
    for i in (0,1):
        assert abs(finite[i]["landed"]-finite[i+2]["landed"])<2e-8
    return dict(scattering=rows, finite=finite)


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    if isinstance(a,str):
        return a==b
    return math.isclose(a,b,rel_tol=2e-8,abs_tol=5e-9)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    result=calc()
    out=HERE/"results.json"
    if ap.parse_args().check:
        assert close(result,json.loads(out.read_bytes()))
    else:
        out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print(json.dumps(result))
