"""Two cells on the A sublattice of a physical alternating chain; exact two-stop scattering."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
CENTRE, STRONG, WEAK = 2.5, 2., .5
TOTALS = np.array([0.,4.7,3.3,8.])
SITES = [0,2]
U = np.sqrt([2/3,1/3])
Q = np.outer(U,U)


def greens(energy):
    w = energy-CENTRE
    a = w*w-STRONG**2-WEAK**2
    b = 2*STRONG*WEAK
    if abs(a)<b:
        root=1j*np.sign(w)*np.sqrt(b*b-a*a)
    else:
        assert abs(a)>b
        root=np.sign(a)*np.sqrt(a*a-b*b)
    # The stable root solves z+z^-1=2a/b, including evanescent orders.
    z=b/(a+root)
    return w/root,z


def amplitudes(total, strength=.6, need_norm=False):
    kernels=[greens(total-m) for m in TOTALS]
    G=np.zeros((8,8),complex)
    V=np.zeros_like(G)
    contact=[np.kron(Q,np.eye(2)),np.kron(np.eye(2),Q)]
    for j,s in enumerate(SITES):
        V[4*j:4*j+4,4*j:4*j+4]=-strength*contact[j]
        for k,t in enumerate(SITES):
            block = np.diag([u*z**abs(s-t) for u,z in kernels])
            G[4*j:4*j+4,4*k:4*k+4]=block
    modes=[i for i,(u,z) in enumerate(kernels) if -u.imag>0]
    columns=[]
    for direction in (1,-1):
        for i in modes:
            u,z=kernels[i]
            src=np.zeros((2,4),complex)
            src[:,i]=[np.sqrt(-u.imag)*z**(direction*s) for s in SITES]
            columns.append(src.ravel())
    B=np.array(columns).T
    T=V@np.linalg.solve(np.eye(8)-G@V,np.eye(8))
    if need_norm:
        return np.linalg.norm(T,2)
    S=np.eye(len(columns))-1j*B.conj().T@T@B
    np.testing.assert_allclose(S.conj().T@S,np.eye(len(columns)),atol=2e-13)
    return modes,S


def run():
    band=[(0.,1.),(4.,5.)]
    differences={round(abs(x-y),10) for x in TOTALS for y in TOTALS if x!=y}
    margin=min(max(lo-v,v-hi,0.) for dif in differences for sign in [-1,1]
               for v in [.5+sign*dif] for lo,hi in band)
    assert abs(margin-.2)<1e-12
    out={}
    for name,e in [("read",.5),("write_A",4.15),("write_B",4.85)]:
        scans=[]
        initials=range(4) if name=="read" else (0,)
        for initial in initials:
            modes,S=amplitudes(e+TOTALS[initial])
            k=modes.index(initial)
            direct,reverse=np.split(S[:,k],2)
            scans.append({"initial":initial,"open_stops":modes,
                          "reflected_at_initial":round(abs(reverse[k])**2,10),
                          "total_per_stop":[round(v,10) for v in abs(direct)**2+abs(reverse)**2]})
            if name=="read":
                assert len(modes)==1
        out[name]=scans
    rates=[entry["reflected_at_initial"] for entry in out["read"]]
    # Bound every read amplitude across a small, explicit nonzero frequency interval.
    halfwidth=1e-7
    errors=[]
    for E in TOTALS:
        deriv=[]
        for other in TOTALS:
            w=.5+E-other-CENTRE
            wmax=abs(w)+halfwidth
            aa=w*w-STRONG**2-WEAK**2
            da=2*wmax*halfwidth
            prod=(abs(aa-2)-da)*(abs(aa+2)-da)
            assert abs(aa-2)>da and abs(aa+2)>da
            root_min=np.sqrt(prod)
            gr=wmax/root_min
            gp=1/root_min+2*wmax**2*(abs(aa)+da)/root_min**3
            zp=2*wmax/root_min
            deriv.append(2*gp+2*gr*zp)
            if other==E:
                ho,hp,phase_slope=gr,gp,zp
        # Use conservative integer majorants with an explicit margin.
        t0=np.ceil(amplitudes(.5+E,need_norm=True))+1
        L=np.ceil(max(deriv))+1
        assert t0*L*halfwidth<.5
        tmax=t0/(1-t0*L*halfwidth)
        amp=2*hp*tmax+ho*(4*np.sqrt(2)*phase_slope*tmax+2*tmax**2*L)
        errors.append(float(np.ceil(2*amp+1)*halfwidth))
    assert max(errors)<min(abs(a-b) for j,a in enumerate(rates) for b in rates[:j])/2
    assert len(set(rates))==4 and out["write_A"][0]["total_per_stop"][-1]>.001
    assert out["write_A"][0]["open_stops"]==[0,2] and out["write_B"][0]["open_stops"]==[0,1]
    assert out["write_B"][0]["total_per_stop"][-1]>.001
    # Brillouin-zone resolvent check away from the propagating bands.
    momenta=2*np.pi*np.arange(4096)/4096
    dispersion2=STRONG**2+WEAK**2+2*STRONG*WEAK*np.cos(momenta)
    for e in [-4.,1.9,3.8,5.2,9.]:
        u,z=greens(e)
        w=e-CENTRE
        for length in [0,1,2,9]:
            numerical=np.mean(w*np.exp(1j*length*momenta)/(w*w-dispersion2))
            np.testing.assert_allclose(numerical,u*z**length,atol=2e-14)
    return {"bands":band,"stops_in_order_00_01_10_11":TOTALS.tolist(),
            "sites_in_cells":SITES,"on_site_attraction":.6,
            "nearest_forbidden_channel_edge_from_read_center":round(margin,8),
            "one_sided_read_and_two_cold_writes":out,
            "read_halfwidth_for_separate_counts":halfwidth,"read_absolute_error_bounds":errors,
            "minimum_center_count_separation":round(min(abs(a-b) for j,a in enumerate(rates) for b in rates[:j]),10)}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    data=(json.dumps(run(),indent=2)+"\n").encode()
    path=HERE/"independent_results.json"
    if cli.parse_args().check:
        assert path.read_bytes()==data
    else:
        path.write_bytes(data)
    print("2091 two allowed bands",hashlib.sha256(data).hexdigest()[:12])
