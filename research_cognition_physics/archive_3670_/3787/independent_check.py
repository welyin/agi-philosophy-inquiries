"""Independent finite translation orbit and integer-transfer control (NumPy)."""
import argparse
import json
import math
import os
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[variable] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
D = json.loads((HERE/"independent_inputs.json").read_text(encoding="utf8"))
NX, NY = D["dimensions"]
NS = NX*NY
R, S = np.triu_indices(NS, 1)
DIST = np.array([min(x, NX-x) + min(y, NY-y) for y in range(NY) for x in range(NX)])
INC = (R[:, None] == np.arange(NS)).astype(float) + (S[:, None] == np.arange(NS))
DEG = D["polynomial_degree"]
K = np.arange(DEG//2+1, DEG+1)
COEFF = np.array([math.lgamma(DEG+1)-math.lgamma(int(k)+1)-math.lgamma(DEG-int(k)+1)
                  for k in K])


def slot(x,y):
    return x%NX + NX*(y%NY)


def hopping(nf, theta, phi):
    g = np.zeros((NS, NS), complex)
    a = 2*np.pi*nf/NS
    for y in range(NY):
        for x in range(NX):
            i = slot(x,y)
            g[slot(x+1,y),i] = -np.exp(1j*(theta-a*NX*y)) if x+1==NX else -1
            g[slot(x,y+1),i] = -np.exp(1j*(a*x+(phi if y+1==NY else 0)))
    return g+g.conj().T


def pair_hamiltonian(nf, tx, ty):
    h = hopping(nf,2*np.pi*tx,2*np.pi*ty)
    e,u = np.linalg.eigh(h)
    p = .5+.5*(e+(1+math.sqrt(3))/2)/D['spectral_radius']
    assert 0 < min(p) and max(p)<1
    q = np.minimum(p,1-p)[:,None]
    tails = np.exp(COEFF + K*np.log(q)+(DEG-K)*np.log1p(-q)).sum(axis=1)
    h1 = (u*(D['high_energy_V']*np.where(p>.5,1-tails,tails))) @ u.conj().T
    i,j = R[:,None],S[:,None]
    h2 = (h1[i,R]*(j==S) + h1[j,S]*(i==R) - h1[i,S]*(j==R) - h1[j,R]*(i==S))
    h2[np.diag_indices(len(R))] += abs(h[R,S])
    return h2


def thermal_density(h2,pin):
    e,v = np.linalg.eigh(h2+np.diag(pin*INC[:,0]))
    thermal = 6.62607015e-34 / 1.380649e-23 * D['V_h_GHz']*1e9
    ans=[]
    for t in D['temperatures_K']:
        w = np.exp(-(e-e[0])*thermal/t)
        ans.append((abs(v)**2 @ (w/w.sum())) @ INC)
    return np.array(ans)


def finite_orbit(nf):
    # Repeated translations y -> theta_x + nf/NY and x -> theta_y - nf/NX.
    orbit = sorted({((j*nf)%NY, (-i*nf)%NX) for j in range(NY) for i in range(NX)})
    unpin,pinned=[],[]
    ox,oy = D['twist_origin_turns']
    for j,i in orbit:
        h=pair_hamiltonian(nf,ox+j/NY,oy+i/NX)
        unpin.append(thermal_density(h,0))
        pinned.append(thermal_density(h,D['pin_V']))
    unpin,pinned=np.array(unpin),np.array(pinned)
    assert abs(unpin.sum(axis=-1)-2).max()<1e-10
    assert abs(pinned.sum(axis=-1)-2).max()<1e-10
    assert abs(unpin.mean(axis=0)-2/NS).max()<1e-9
    rows={}
    for nt,t in enumerate(D['temperatures_K']):
        d=unpin.mean(axis=0)[nt]-pinned.mean(axis=0)[nt]
        rows[str(t)]={
            'single_twist_unpinned_site_range_e':[unpin[0,nt].min(),unpin[0,nt].max()],
            'orbit_mean_unpinned_max_departure_e':abs(unpin.mean(axis=0)[nt]-2/NS).max(),
            'pinned_deficit_with_matched_unpinned_e':[d[DIST<=r].sum() for r in range(5)],
            'pinned_deficit_with_filling_one_third_reference_e':[
                d[DIST<=r].sum()+(nf/3-2)*sum(DIST<=r)/NS for r in range(5)]}
    return {'twist_count':len(orbit),'temperatures':rows}


def integer_control():
    # Two distinct occupied sites per preparation; the classical translation label is paid.
    old=np.zeros(NS);new=np.zeros(NS);pairs=[]; received=[]
    for y in range(NY):
        for x in range(NX):
            a=(slot(x,y),slot(x+1,y+1))
            b=tuple(site+3 if site%NX==0 else site for site in a)
            assert len(set(b))==2
            old[list(a)]+=1/NS
            new[list(b)]+=1/NS
            pairs.append(tuple(sorted(b)))
            received.append(int(a!=b))
    assert len(set(pairs))==NS and abs(old-2/NS).max()<1e-14
    d=old-new
    vals=[d[DIST<=radius].sum() for radius in range(5)]
    assert np.allclose(vals,[1/9,1/3,1/3,2/9,0])
    return {'ball_deficit_e':vals,'per_site_deficit_e':d.tolist(),
            'probability_one_whole_e_moved':sum(received)/NS,
            'single_run_variance_transferred_e_squared':np.var(received),
            'distinct_source_and_final_configurations':len(set(pairs)),
            'bath_or_rate_model_required':False}


def clean(x):
    if isinstance(x,dict):
        return {k:clean(v) for k,v in x.items()}
    if isinstance(x,list):
        return [clean(v) for v in x]
    if isinstance(x,(float,np.floating)):
        return 0. if abs(x)<2e-10 else float(format(x,'.8g'))
    return x


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--check',action='store_true')
    args=ap.parse_args()
    result=clean({'area_sites':[int(sum(DIST<=r)) for r in range(5)],
                  'uniform_reference_offsets_for_Nphi7_e':[sum(DIST<=r)/54 for r in range(5)],
                  'flux':{str(nf):finite_orbit(nf) for nf in D['N']},
                  'integer_transfer_control':integer_control()})
    p=HERE/'independent_results.json'
    if args.check:
        assert result==json.loads(p.read_text(encoding='utf8'))
        print('PASS: 1/18 finite twist orbits, two temperatures, fixed-charge count and integer rival')
    else:
        p.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
        print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()