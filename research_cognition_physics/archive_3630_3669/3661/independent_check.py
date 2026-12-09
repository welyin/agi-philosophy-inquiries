"""Resolved local node-force counting for a clamped filled Fermi chain."""
import argparse
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
CFG=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
BAND=json.loads((HERE/CFG["archived_band"]).read_text(encoding="utf8"))[-1]["root"]


def read(m, include_packet, gate, delays):
    length=CFG["length"]
    n=np.arange(length)
    spacing=2*np.pi/length
    q=spacing*gate
    h=np.diag(m*(-1.)**n).astype(complex)
    weights=dict(zip((1,3),(np.cos(BAND["angle"]),-np.sin(BAND["angle"]))))
    d=np.zeros_like(h)
    for r,j in weights.items():
        h[n,(n+r)%length]=-1j*j
        h[(n+r)%length,n]=1j*j
        for start in (0,length-r):
            end=(start+r)%length
            gain=(float(start==0)-float(end==0))/r
            value=-1j*j*gain*(np.sin(q*start)+np.sin(q*end))/2
            d[start,end]=value*CFG["bridge_fractional_slope"]
            d[end,start]=d[start,end].conj()
    energies,v=np.linalg.eigh(h)
    c=v[:,energies<0]@v[:,energies<0].conj().T
    if include_packet:
        wave=np.zeros(length,complex)
        for a in CFG["calibration_modes"]:
            k=a*spacing
            fk=sum(2*j*np.sin(r*k) for r,j in weights.items())
            up=np.array([np.hypot(fk,m)+fk,m])
            up/=np.linalg.norm(up)
            wave+=np.exp(1j*k*n)*(up[0]+up[1]*(-1.)**n)
        wave/=np.linalg.norm(wave)
        assert np.linalg.norm(c@wave)<1e-13
        c+=np.outer(wave,wave.conj())
    val,vec=np.linalg.eigh(d)
    scale=np.sqrt(sum((j*np.sin(r*q)/r)**2/2 for r,j in weights.items()))
    assert np.allclose(val[[0,-1]],[-scale,scale]) and np.max(abs(val[1:-1]))<1e-13
    ports=vec[:,[-1,0]]
    corr=ports.conj().T@c@ports
    both=np.linalg.det(corr).real
    p,mn=corr.diagonal().real-both
    variance=scale**2*((p+mn)-(p-mn)**2)
    avg=scale*(p-mn)
    expect=np.trace(c@d).real
    hole=np.eye(length)-c
    assert abs(avg-expect)<1e-14
    assert abs(variance-np.trace(c@d@hole@d).real)<1e-14
    moment=[]
    for delay in delays:
        phase=(v*np.exp(-1j*energies*delay))@v.conj().T
        later=phase.conj().T@d@phase
        conn=np.trace(c@later@hole@d)
        moment.append(float(conn.real))
    return dict(d_star=scale,mean_D=avg,probabilities_plus_zero_minus=[p,1-p-mn,mn],
                weak_order_node_rate_std=np.sqrt(variance)/CFG["rod_mass"],
                clamped_symmetrized_connected_D=moment)


def compute():
    delays=[0.,.24,2.,7.]
    rows={}
    for mass in sorted(BAND["masses"]):
        for packet in (False,True):
            for gate in (1,2):
                key=f"m{mass:.6f}_extra{int(packet)}_q{gate}"
                rows[key]=read(mass,packet,gate,delays)
    return dict(clamped_delays=delays,rows=rows)


def normalized(x):
    if isinstance(x,dict):
        return {k:normalized(v) for k,v in x.items()}
    if isinstance(x,list):
        return [normalized(v) for v in x]
    if isinstance(x,(float,np.floating)):
        return 0. if abs(x)<1e-13 else float(f"{x:.9g}")
    return x


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    opts=parser.parse_args()
    path=HERE/"independent_results.json"
    result=normalized(compute())
    if opts.check:
        if json.loads(path.read_text(encoding="utf8"))!=result:
            raise SystemExit("3661 independent mismatch")
        print("3661 independent OK")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")

