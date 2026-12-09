"""Torque-free charge packet: actual bond moment and time-resolved physical shear."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE/"inputs.json").read_bytes())


def ft(state):
    return np.fft.fft2(state,axes=(0,1),norm="ortho")


def ift(state):
    return np.fft.ifft2(state,axes=(0,1),norm="ortho")


class Sample:
    def __init__(self, pitch, mass, spin):
        self.a, self.m, self.s = pitch, mass, spin
        self.n = round(CFG["length"]/pitch)
        nodes = np.arange(self.n)
        k = 2*np.pi*np.fft.fftfreq(self.n,d=pitch)
        self.kx,self.ky = k[:,None],k[None,:]
        self.fx,self.fy = np.sin(self.kx*pitch)/pitch,np.sin(self.ky*pitch)/pitch
        self.v,self.q = CFG["v"],CFG["charge"]
        self.d = self.v*(self.fx+1j*spin*self.fy)
        self.e = np.sqrt(mass**2+abs(self.d)**2)
        x = (nodes-self.n//2)*pitch
        self.x,self.y = x[:,None],x[None,:]
        self.window = self.aperture(self.x,self.y)
        self.quad = self.q*(self.x**2-self.y**2)*self.window
        self.ax = -self.y*self.aperture(self.x+pitch/2,self.y)/2
        self.ay = self.x*self.aperture(self.x,self.y+pitch/2)/2

    def aperture(self,x,y):
        lo,hi = CFG["electrode_full_radius"],CFG["electrode_outer_radius"]
        z = np.clip((np.sqrt(x*x+y*y)-lo)/(hi-lo),0,1)
        return 1-z**3*(10+z*(-15+6*z))

    def h(self,p):
        a,b = p[:,:,0],p[:,:,1]
        return np.stack((self.m*a+self.d.conj()*b,self.d*a-self.m*b),axis=-1)

    def prepare(self,width):
        envelope = np.exp(-(self.kx**2+self.ky**2)/(4*width**2))
        shift = (1-2*((np.arange(self.n)[:,None]+np.arange(self.n)[None,:])%2))
        a = np.sqrt((self.e+self.m)/(2*self.e))
        b = self.d/np.sqrt(2*self.e*(self.e+self.m))
        return (envelope*shift/np.linalg.norm(envelope))[:,:,None]*np.stack((a,b),axis=-1)

    def stress(self,p):
        # Actual force -partial_u h; tangent of each spin hopping rotates on its axial edge.
        lower = -self.v*(self.fy+1j*self.s*self.fx)
        return np.stack((lower.conj()*p[:,:,1],lower*p[:,:,0]),axis=-1)

    def magnetic(self,p):
        pos=ift(p)
        a,b=pos[:,:,0],pos[:,:,1]
        xx=a.conj()*np.roll(b,-1,axis=0)+b.conj()*np.roll(a,-1,axis=0)
        yy=1j*self.s*(-a.conj()*np.roll(b,-1,axis=1)+b.conj()*np.roll(a,-1,axis=1))
        bond = self.q*self.v*np.sum(self.ax*xx.real+self.ay*yy.real)
        field = CFG["magnetic_check_B"]
        def applied_energy(B):
            return self.v/self.a*np.sum((xx*np.exp(-1j*self.q*self.a*B*self.ax)
                                       +yy*np.exp(-1j*self.q*self.a*B*self.ay)).imag)
        finite = -(applied_energy(field)-applied_energy(-field))/(2*field)
        assert abs(bond-finite)<1e-7
        # Each site samples the average of its four adjacent oriented plaquettes.
        flux=(self.ax+np.roll(self.ay,-1,axis=0)-np.roll(self.ax,-1,axis=1)-self.ay)/self.a
        onsite=(flux+np.roll(flux,1,axis=0)+np.roll(flux,1,axis=1)
                +np.roll(np.roll(flux,1,axis=0),1,axis=1))/4
        assert abs(onsite.sum()) < 1e-8
        pauli=CFG["extra_pauli_moment"]*self.s*np.sum(onsite*(abs(a)**2+abs(b)**2))
        return float(bond),float(finite),float(bond+pauli)

    def split(self,p):
        pos = .5*(p+self.h(p)/self.e[:,:,None])
        return pos,p-pos

    def free(self,p,time):
        return np.cos(self.e*time)[:,:,None]*p-1j*(np.sin(self.e*time)/self.e)[:,:,None]*self.h(p)

    def impulse(self,p,sign,duration=0,steps=1):
        phase=np.exp(-1j*sign*CFG["pulse_area"]*self.quad/steps)[:,:,None]
        if duration==0:
            return ft(ift(p)*phase)
        dt=duration/steps
        state=self.free(p,dt/2)
        for j in range(steps):
            state=ft(ift(state)*phase)
            state=self.free(state,dt if j+1<steps else dt/2)
        return state

    def meter(self,p):
        upper,lower=self.split(p)
        fu,fl=self.stress(upper),self.stress(lower)
        dc=float((np.vdot(upper,fu)+np.vdot(lower,fl)).real)
        cross=np.sum(upper.conj()*fl,axis=-1)
        timed=[]
        for start,width in CFG["force_windows"]:
            evolution=np.exp(2j*self.e*(start+width/2))*np.sinc(self.e*width/np.pi)
            timed.append(float(dc+2*np.sum(cross*evolution).real))
        return np.array(timed),dc,float(np.vdot(lower,lower).real)

    def vacuum_cost(self):
        phase=np.exp(-1j*CFG["pulse_area"]*self.quad)
        transfer=abs(np.fft.fft2(phase)/self.n**2)**2
        autocorr=0.
        for component in [self.v*self.fx/self.e,self.v*self.fy/self.e,self.m/self.e]:
            autocorr += np.fft.ifft2(abs(np.fft.fft2(component))**2).real
        # Two time-reversed blocks; overlap squared per block is (1-dhat.dhat')/2.
        pairs=float(np.sum(transfer*(self.n**2-autocorr)))
        work=0.
        for axis,component in [(0,self.v*self.fx),(1,self.v*self.fy)]:
            link=np.mean(phase.conj()*np.roll(phase,-1,axis=axis))
            work += 2*np.sum(component**2/self.e)*(1-link.real)
        return dict(expected_promoted_pairs=pairs,excess_energy=float(work),occupied_before=2*self.n**2)


def sample_row(pitch,mass,s,width):
    sample=Sample(pitch,mass,s)
    p=sample.prepare(width)
    moment,probe,pauli=sample.magnetic(p)
    envelope=np.sum(abs(p)**2,axis=2)
    ec=np.sqrt(mass**2+sample.v**2*(sample.kx**2+sample.ky**2))
    continuum=float(np.sum(envelope*s*sample.q*sample.v**2*(ec+mass)/(4*ec**2)))
    high=float(np.sum(envelope*(ec-mass)/(2*ec)))
    pos=ift(p)
    outside=float(np.sum(abs(pos)**2*(1-sample.window)[:,:,None]))
    def read(duration=0.,steps=1):
        kicked=[sample.impulse(p,sign,duration,steps) for sign in (1,-1)]
        rows=[sample.meter(state) for state in kicked]
        original=np.vdot(p,sample.h(p)).real
        unit=8*CFG["pulse_area"]
        return dict(force_diff_over_8k=((rows[0][0]-rows[1][0])/unit).tolist(),
                    dephased_over_8k=(rows[0][1]-rows[1][1])/unit,
                    kicked_negative_band_weights=[r[2] for r in rows],
                    work_added_by_one_injected_particle=[float(np.vdot(z,sample.h(z)).real-original) for z in kicked])
    out=dict(a=pitch,m=mass,spin=s,sigma_k=width,magnetic_moment=moment,
            source_finite_difference=probe,magnetic_with_additional_pauli_port=pauli,
            continuum_gaussian_moment=continuum,
            continuum_lower_orbital_population=high,outside_weighted_aperture=outside,
            sudden=read())
    if pitch==CFG["pitches"][0] and mass==CFG["masses"][0] and s==1 and width==CFG["momentum_sigma"]:
        out["sudden_sea_cost"]=sample.vacuum_cost()
        finite=[read(CFG["pulse_duration"],n) for n in CFG["pulse_steps"]]
        out["finite_pulse"]=finite[-1]
        out["step_refinement"]=float(np.max(abs(np.array(finite[0]["force_diff_over_8k"])
                                             -finite[1]["force_diff_over_8k"])))
    return out


def run():
    m1,m2=CFG["masses"]
    a1,a2=CFG["pitches"]
    width=CFG["momentum_sigma"]
    settings=[(a1,m1,1,width),(a1,m1,-1,width),(a2,m1,1,width),
              (a1,m2,1,width),(a1,m1,1,CFG["held_sigma"])]
    rows=[sample_row(*params) for params in settings]
    assert abs(rows[0]["magnetic_moment"]+rows[1]["magnetic_moment"])<1e-11
    assert np.max(abs(np.array(rows[0]["sudden"]["force_diff_over_8k"])
                      +rows[1]["sudden"]["force_diff_over_8k"]))<1e-10
    return rows


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,abs_tol=3e-9,rel_tol=1e-8)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    values=run()
    file=HERE/"results.json"
    if args.check:
        assert close(values,json.loads(file.read_bytes())), "3519 results mismatch"
        print("3519 check passed")
    else:
        file.write_text(json.dumps(values,indent=2)+"\n",encoding="utf8")
