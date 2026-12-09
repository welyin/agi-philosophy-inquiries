"""Voltage on six contacts, one strain actuator, and straight physical magnetic bonds."""
import argparse
import json
import math
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT / "inputs.json").read_bytes())
POS = np.asarray(CFG["positions"],float)
EDGES = CFG["edges"]
CYCLE = np.asarray(CFG["cycles"])
INC = np.zeros((len(EDGES),len(POS)))
for e,(i,j) in enumerate(EDGES):
    INC[e,i],INC[e,j]=-1,1
assert np.all(CYCLE @ INC == 0)
AXIS = np.array([1 if POS[i,1]==POS[j,1] else -1 for i,j in EDGES])


def transfer_bond(m, strength, length):
    """Bound even/odd energies of an isolated attractive double contact; derivative at fixed strength."""
    gamma=m*strength
    assert gamma*length>1
    z=[]
    dz=[]
    for parity in (1,-1):
        lo,hi=1e-12,2.1*gamma
        for _ in range(58):
            mid=(lo+hi)/2
            if mid-gamma*(1+parity*math.exp(-mid*length))>0:
                hi=mid
            else:
                lo=mid
        k=(hi+lo)/2
        delta=parity*gamma*math.exp(-k*length)
        dk=-delta*k/(1+delta*length)
        value=math.exp(-k*k/(2*m))
        z.append(value)
        dz.append(-value*k*dk*length/m)
    return (z[1]-z[0])/2,(dz[1]-dz[0])/2


def fixture(m,u,phases,B=0.):
    pos=POS*np.exp([u,-u])
    A=np.diag(CFG["anchor_energies"]).astype(complex)
    Au=np.zeros_like(A)
    Ab=np.zeros_like(A)
    areas=[]
    gamma=[]
    for e,(i,j) in enumerate(EDGES):
        x,y=pos[i]
        xx,yy=pos[j]
        area=(x*yy-y*xx)/2
        areas.append(area)
        t,tdot=transfer_bond(m,CFG["integrated_depths"][e],np.linalg.norm(pos[i]-pos[j]))
        gamma.append(AXIS[e]*tdot/t)
        angle=0. if AXIS[e]==1 else phases[int(POS[i,0])]
        h=-t*np.exp(1j*(angle+B*area))
        for op,value in ((A,h),(Au,h*gamma[-1]),(Ab,1j*area*h)):
            op[j,i],op[i,j]=value,value.conjugate()
    return A,Au,Ab,np.asarray(gamma),np.asarray(areas)


def electrode(gamma,areas):
    loop_map=CYCLE @ (gamma[:,None]*INC)
    target=8*(CYCLE@areas)
    v,_,rank,_=np.linalg.lstsq(loop_map,target,rcond=None)
    assert rank==2 and np.linalg.norm(loop_map@v-target)<1e-12
    assert abs(v.sum())<1e-11
    return v,loop_map,target


def lines(A,Au,Ab,v):
    z,V=np.linalg.eigh(A)
    assert z[0]>0 and min(np.diff(z))>1e-4
    obs=V.conj().T @ (v[:,None]*V)
    actuator=V.conj().T@Au@V
    magnetic=V.conj().T@Ab@V
    levels=[]
    for n,zn in enumerate(z):
        omega=np.log(z/zn)
        other=abs(omega)>1e-12
        W=np.ones_like(z)
        deriv=np.full_like(z,1/zn)
        W[other]=np.expm1(omega[other])/omega[other]
        deriv[other]=omega[other]/(z[other]-zn)
        weights=np.imag(obs[n,:]*actuator[:,n]*deriv)
        levels.append([float(W@weights/4),float(-magnetic[n,n].real/zn)])
    return np.asarray(levels)


def read(m,u,phase):
    A,Au,Ab,gamma,a=fixture(m,u,phase)
    v,M,y=electrode(gamma,a)
    levels=lines(A,Au,Ab,v)
    assert np.max(abs(levels[:,0]-levels[:,1]))<1e-12
    # One ordinary electrode pattern x*y and a single gain, set on the first geometric loop.
    naive=POS[:,0]*POS[:,1]
    naive=naive*y[0]/(M@naive)[0]
    flaw=(M@naive-y)[1]
    raw=lines(A,Au,Ab,naive)
    # Recover the gauge-gradient potential that differentiates magnetic and calibrated electric readouts.
    diff=(gamma[:,None]*INC)@v-8*a
    chi=np.linalg.lstsq(INC,diff,rcond=None)[0]
    assert np.linalg.norm(INC@chi-diff)<1e-11
    return levels,raw[:,0],v,flaw,gamma


def spectrum(m,u,phase,B):
    return np.log(np.linalg.eigvalsh(fixture(m,u,phase,B)[0]))


def run():
    output=[]
    b,h=CFG["field_step"],CFG["calibration_strain_step"]
    u=CFG["held_strain"]
    for m in CFG["masses"]:
        for phase in CFG["internal_vertical_phases"]:
            pair,naive,v,miss,gamma=read(m,0,phase)
            muB=-(spectrum(m,0,phase,b)-spectrum(m,0,phase,-b))/(2*b)
            mu_u=(read(m,u+h,phase)[0][:,0]-read(m,u-h,phase)[0][:,0])/(2*h)
            force=-(spectrum(m,u+h,phase,b)-spectrum(m,u-h,phase,b)
                    -spectrum(m,u+h,phase,-b)+spectrum(m,u-h,phase,-b))/(4*h*b)
            assert max(abs(muB-pair[:,0]))<2e-6 and max(abs(force-mu_u))<2e-5
            # Test the unseen strain derivative of the assembled bonds independently.
            A,Au,*_=fixture(m,u,phase)
            numeric=(fixture(m,u+h,phase)[0]-fixture(m,u-h,phase)[0])/(2*h)
            assert np.linalg.norm(numeric-Au)<1e-6
            output.append({"mass":m,"vertical_phases":phase,"contact_voltages":v.tolist(),
                           "bond_log_slopes":gamma.tolist(),"single_pattern_missed_second_flux_times8":float(miss),
                           "levels":[{"n":n,"mixed_mu":pair[n,0],"finite_B_mu":muB[n],"one_pattern_mu":naive[n],
                                      "zero_B_force_per_B":mu_u[n],"held_force_per_B":force[n]}
                                     for n in CFG["selected_levels"]]})
    return output


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=4e-6,abs_tol=8e-9)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=run()
    file=ROOT/"results.json"
    if args.check:
        assert close(result,json.loads(file.read_bytes()))
        print("3524 both loop fluxes, six eigenlevels, two materials, and magnetic stress verified")
    else:
        file.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
