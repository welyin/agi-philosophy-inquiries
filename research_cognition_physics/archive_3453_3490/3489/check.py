"""Real charged dimers on a backtracking and a straight three-link rail."""
import argparse
import json
import math
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
import numpy as np


HERE=Path(__file__).resolve().parent
I=np.eye(2)
X=np.array([[0.,1.],[1.,0.]])
Z=np.diag([1.,-1.])


def triple(a,b,c):
    return np.kron(a,np.kron(b,c))


GAMMA=[triple(Z,I,I),triple(X,Z,I),triple(X,X,Z)]
BETA=triple(X,X,X)


class Material:
    def __init__(self,cfg,theta):
        self.D=cfg["relay_energy"]
        self.v0=cfg["middle_hop"]
        self.j=math.cos(theta)
        hp=cfg["positive_arm_at_zero_probe_energy"]
        self.sign=np.array(cfg["signs"])
        self.base=np.sqrt(np.array([hp+math.sin(theta),hp])*(self.D**2-self.v0**2)/self.v0)
        self.pos=np.array(cfg["arm_station_offsets"])
        self.decay=cfg["decay_length"]
        self.mu=-self.self_energy(0.,self.parts(0.))[0]

    def parts(self,u):
        s=np.expm1([u,-u,0.])/self.decay
        return (self.j*np.exp(-s),
                self.base[None,:]*np.exp(-s[:,None]*self.pos[None,:,0]),
                self.v0*np.exp(-s))

    def self_energy(self,z,parts):
        _,t,v=parts
        d=z-self.D
        shift=0.
        shift_z=0.
        h, hz=[], []
        for j in range(3):
            den=d*d-v[j]**2
            weight=2*(t[j]@t[j])
            net=(t[j]**2@self.sign)*v[j]/den
            shift=shift+weight*d/den
            shift_z=shift_z-weight*(d*d+v[j]**2)/den**2
            h.append(net)
            hz.append(-2*d*net/den)
        return shift,h,shift_z,hz

    def poles(self,k,m,u,branch):
        parts=self.parts(u)
        z=branch*np.sqrt(m*m+sum((2*self.j*np.sin(a))**2 for a in k))
        for it in range(8):
            shift,h,shift_z,hz=self.self_energy(z,parts)
            f=[2*(parts[0][j]*np.sin(k[j])+h[j]*np.sin(3*k[j])) for j in range(3)]
            e=np.sqrt(m*m+sum(a*a for a in f))
            dz=1-shift_z-branch*sum(f[j]*2*hz[j]*np.sin(3*k[j]) for j in range(3))/e
            err=z-self.mu-shift-branch*e
            if np.max(abs(err))<3e-13:
                break
            z=z-err/dz
        assert np.max(abs(err))<3e-12
        return z,1/dz,np.asarray(h) if np.ndim(z)==0 else h

    def blocks(self,k,m,u):
        short,t,v=self.parts(u)
        # Bright 8-dimensional parity block and 12 charged relay-orbital blocks per internal mode.
        h=np.zeros((104,104),complex)
        hu=np.zeros_like(h)
        coordinates=np.zeros((104,3))
        eye=np.eye(8)
        h[:8,:8]=self.mu*eye+m*BETA
        strain=np.array([math.exp(u),-math.exp(-u),0.])/self.decay
        for j in range(3):
            active=2*short[j]*math.sin(k[j])*GAMMA[j]
            h[:8,:8]+=active
            hu[:8,:8]-=strain[j]*active
            for rail,sign in enumerate(self.sign):
                i=8+16*(2*j+rail)
                l,r=slice(i,i+8),slice(i+8,i+16)
                w=-1j*sign*np.exp(3j*k[j])*GAMMA[j]
                h[l,l]=h[r,r]=self.D*eye
                for a,b,val,dist in [(slice(0,8),l,t[j,rail]*eye,self.pos[rail,0]),
                                       (l,r,v[j]*eye,1),(r,slice(0,8),t[j,rail]*w,self.pos[rail,0])]:
                    h[a,b]=val
                    h[b,a]=val.conj().T
                    hu[a,b]=-dist*strain[j]*val
                    hu[b,a]=hu[a,b].conj().T
                coordinates[l,j],coordinates[r,j]=self.pos[rail]
        return h,hu,coordinates


def read_mode(mat,k,m,q,du):
    z,weight,h3=mat.poles(k,m,0.,1)
    full,hu,pos=mat.blocks(k,m,0.)
    eig,v=np.linalg.eigh(full)
    ids=abs(eig-z)<1e-9
    assert np.count_nonzero(ids)==4
    states=v[:,ids]
    psi=states[:,0]
    norm=np.vdot(psi[:8],psi[:8]).real
    assert abs(norm-weight)<2e-12
    def exp(op):
        return np.vdot(psi,op@psi).real
    force=-exp(hu)
    assert np.linalg.norm(states.conj().T@hu@states+force*np.eye(4))<3e-11
    fd=(mat.poles(k,m,-du,1)[0]-mat.poles(k,m,du,1)[0])/(2*du)
    assert abs(force-fd)<2e-6
    forces=[]
    mask=np.zeros_like(hu)
    mask[:8,:8]=hu[:8,:8]
    forces.append(-exp(mask))
    for r in range(2):
        mask[:]=0
        for j in range(3):
            start=8+16*(2*j+r)
            ix=list(range(start,start+16))
            mask[ix,:]=hu[ix,:]
            mask[:,ix]=hu[:,ix]
        forces.append(-exp(mask))
    assert abs(sum(forces)-force)<1e-10
    speed=[]
    clock_by_scale=[[],[],[]]
    for j in (0,1):
        direction=np.eye(3)[j]
        speed.append((mat.poles(k+du*direction,m,0.,1)[0]-mat.poles(k-du*direction,m,0.,1)[0])/(2*du))
        for row,scale in zip(clock_by_scale,(1,4,16)):
            dq=q/scale
            powers=[]
            for d in (dq,-dq):
                source=np.exp(1j*d*pos[:,j,None])*states
                other=mat.blocks(k+d*direction,m,0.)[0]
                kicked=(z*source+other@source)/2
                powers.append(kicked.conj().T@kicked)
            op=(powers[0]-powers[1])/(2*dq)
            avg=np.trace(op).real/len(op)
            assert np.linalg.norm(op-avg*np.eye(4))<2e-10
            row.append(avg)
    parts=mat.parts(0.)
    arm=parts[1][0]**2*parts[2][0]/((z-mat.D)**2-parts[2][0]**2)*mat.sign
    gamma=2*mat.pos[:,0]+1+2*parts[2][0]**2/((z-mat.D)**2-parts[2][0]**2)
    effective=arm@gamma/sum(arm)
    return dict(energy=z, relay_population=1-weight, signed_three_hop=h3[0], gamma3_fixed_energy=effective,
                handle_force=force, force_short_negative_positive_arms=forces, kinetic_stress=k[0]*speed[0]-k[1]*speed[1],
                finite_q_clock_stress=(k[0]*clock_by_scale[0][0]-k[1]*clock_by_scale[0][1])/z,
                longer_wave_clock_stress=[(k[0]*r[0]-k[1]*r[1])/z for r in clock_by_scale[1:]],
                extra_work_to_plus_minus_point01=[mat.poles(k,m,s,1)[0]-z for s in (.01,-.01)])


def isolated(mat,times):
    s=math.log(mat.base[1]/mat.base[0])
    node=math.log1p(s*mat.decay)
    rows=[]
    for u in (0.,node,-.15):
        _,t,v=mat.parts(u)
        h=np.zeros((6,6))
        for r in range(2):
            l=1+2*r
            h[l,l]=h[l+1,l+1]=mat.D
            for a,b,j in ((0,l,t[0,r]),(l,l+1,v[0]),(l+1,5,t[0,r]*mat.sign[r])):
                h[a,b]=h[b,a]=j
        e,w=np.linalg.eigh(h)
        readings=[]
        for time in times:
            p=abs(w@(np.exp(-1j*e*time)*w[0]))**2
            readings.append(dict(time=time,right=p[-1],relays=p[1:-1].sum()))
        if u==node:
            assert max(r["right"] for r in readings)<1e-22
        rows.append(dict(u=u,net_three_hop_at_zero=mat.self_energy(0,mat.parts(u))[1][0],out=readings))
    return rows


def run():
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    strain=json.loads((HERE/cfg["strain_source"]).read_bytes())
    root=json.loads((HERE/cfg["calibrated_band"]).read_bytes())[-1]["root"]
    mat=Material(cfg,root["angle"])
    L=strain["sites_per_axis"]
    q=2*math.pi/L
    masses=sorted(root["masses"])
    modes=[]
    for idx in cfg["mode_indices"]:
        k=q*np.asarray(idx)
        modes.append(dict(index=idx,light_heavy=[read_mode(mat,k,m,q,cfg["norm_force_step"]) for m in masses]))
    grid=2*math.pi*np.arange(L)/L
    k=np.ix_(grid,grid,grid)
    def sea(u):
        return sum(mat.poles(k,m,u,-1)[0].mean() for m in masses)
    eps=cfg["sea_step"]
    baseline=sea(0.)
    curv=[]
    for step in (eps,eps/2):
        plus,minus=sea(step),sea(-step)
        assert abs(plus-minus)<1e-12
        curv.append((plus+minus-2*baseline)/step**2)
    assert abs(curv[0]-curv[1])<.001
    return dict(onsite_active=mat.mu,positive_negative_endpoint_couplings=mat.base[::-1].tolist(),
                bare_masses=masses,filled_sea_per_site=baseline,sea_curvature_two_steps=curv,
                stiffness_with_old_support=curv[-1]+strain["elastic_stiffness_per_original_site"],
                stiffness_with_new_support=curv[-1]+cfg["restoring_stiffness_per_original_site"],
                modes=modes,isolated_bridge=isolated(mat,cfg["bridge_test_times"]))


def close(x,y):
    if isinstance(x,dict):
        return x.keys()==y.keys() and all(close(x[k],y[k]) for k in x)
    if isinstance(x,list):
        return len(x)==len(y) and all(close(a,b) for a,b in zip(x,y))
    return math.isclose(x,y,rel_tol=2e-8,abs_tol=3e-7)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    result=run()
    path=HERE/"results.json"
    if args.check:
        if not close(result,json.loads(path.read_bytes())):
            raise SystemExit("3489 results mismatch")
        print("3489 check passed")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
