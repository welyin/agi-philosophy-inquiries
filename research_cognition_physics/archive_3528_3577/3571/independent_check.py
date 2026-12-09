"""Exact small junction with endpoint and carried-orbital Fermi signs kept separately."""
import itertools
import json
import math
import os
from pathlib import Path
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np


T = math.exp(15/32)
POS = np.array([(0,0),(1,0),(1,1),(0,1)],dtype=float)/4
LINK = [(i,(i+1)%4) for i in range(4)]


def sign(numbers):
    inversions=sum(x>y for i,x in enumerate(numbers) for y in numbers[i+1:])
    return (-1)**inversions


def index_basis(n):
    configurations=[]
    for a in itertools.combinations(range(4),n):
        for b in itertools.combinations(range(4),n):
            available=(*a,*(4+2*i+j for i in b for j in [0,1]))
            for occ in itertools.combinations(available,n):
                configurations.append((a,b,occ))
    return configurations


def hamiltonian(n, flux=0.):
    basis=index_basis(n)
    index={s:i for i,s in enumerate(basis)}
    mat=np.zeros((len(basis),len(basis)),dtype=complex if flux else float)
    current=np.zeros_like(mat) if flux else None
    locked=[]
    for col,(a,b,occ) in enumerate(basis):
        if a==occ:
            locked.append(col)
        mat[col,col]=4*n*T+sum(o>=4 for o in occ)
        for family,nodes in enumerate([a,b]):
            for origin,dest in LINK:
                if origin not in nodes or dest in nodes:
                    continue
                moved=[dest if z==origin else z for z in nodes]
                sign_node=sign(moved)
                carried={origin:dest} if not family else {4+2*origin+j:4+2*dest+j for j in [0,1]}
                out=[carried.get(o,o) for o in occ]
                key=(tuple(sorted(moved)),b) if not family else (a,tuple(sorted(moved)))
                row=index[(*key,tuple(sorted(out)))]
                phase_link=(family==0 and origin==3)
                hop=-T*sign_node*sign(out)
                if flux and phase_link:
                    hop*=np.exp(1j*flux)
                    current[row,col]=-1j*hop
                    current[col,row]=np.conj(current[row,col])
                mat[row,col]=hop
                mat[col,row]=np.conj(hop)
        for i,j in itertools.product(a,b):
            r=POS[i]-POS[j]
            v=r*math.exp((1-np.dot(r,r))/2)
            for c,amp in enumerate(v):
                dest=4+2*j+c
                if i not in occ or dest in occ:
                    continue
                out=[dest if o==i else o for o in occ]
                row=index[(a,b,tuple(sorted(out)))]
                mat[row,col]=mat[col,row]=amp*sign(out)
    return mat,current,np.array(locked)


def isolated(n):
    mat,_,locked=hamiltonian(n)
    energies=np.linalg.eigvalsh(mat)
    locked_mat=mat[np.ix_(locked,locked)]
    return dict(n=n,dimension=len(mat), energy=float(energies[0]),
                locked_A_trial=float(np.linalg.eigvalsh(locked_mat)[0]))


def finite_flux():
    n=2
    phi=math.pi/3
    mat,current,locked=hamiltonian(n,phi)
    vals,vecs=np.linalg.eigh(mat)
    gap=vals[1]-vals[0]
    gs=vecs[:,0]
    actual=float(np.vdot(gs,current@gs).real)
    d=.0002
    side=[np.linalg.eigvalsh(hamiltonian(n,phi+j*d)[0])[0] for j in [-1,1]]
    slope=-(side[1]-side[0])/(2*d)
    assert gap>1e-5 and abs(slope-actual)<1e-6
    probs=[float(sum(abs(gs[i])**2 for i,(_,_,occ) in enumerate(index_basis(n))
                 if sum(o>=4 for o in occ)==j)) for j in range(3)]
    return dict(phi=phi,energy=float(vals[0]), gap=float(gap),
                signed_A_link_current=actual, energy_difference_current=float(slope),
                probabilities_electrons_on_B=probs)


def compute():
    rows=[isolated(n) for n in range(5)]
    analytic_locked=(6-math.sqrt(8))*T
    assert abs(rows[2]["locked_A_trial"]-analytic_locked)<1e-11
    assert rows[2]["energy"]<=analytic_locked<4*T
    return dict(t=T,site_step=.25,isolated_square_rows=rows,
                chemical_work_add_one_A_B_partner=[b['energy']-a['energy'] for a,b in zip(rows,rows[1:])],
                n2_naive_two_free_fermi_kinetic=4*T, n2_correlated_kinetic_witness=analytic_locked,
                n2_common_flux_trial=finite_flux())


def compare(x,y):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for k in x:compare(x[k],y[k])
    elif isinstance(x,(tuple,list)):
        assert len(x)==len(y)
        for a,b in zip(x,y):compare(a,b)
    else:
        assert math.isclose(x,y,rel_tol=1e-7,abs_tol=1e-8),(x,y)


if __name__=="__main__":
    dest=Path(__file__).with_name("independent_results.json")
    value=compute()
    if sys.argv[1:]==["--check"]:
        compare(value,json.loads(dest.read_text(encoding="utf-8")))
        print("3571 independent OK")
    elif not sys.argv[1:]:
        dest.write_text(json.dumps(value,indent=2)+"\n",encoding="utf-8")
    else:
        raise SystemExit("use --check or no argument")
