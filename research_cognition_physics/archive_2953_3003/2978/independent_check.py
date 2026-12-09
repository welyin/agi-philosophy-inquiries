"""Spin-sector propagation by short Taylor steps plus independent first-photon perturbation theory."""
import argparse
import importlib.util
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("old_material", HERE.parent/"2974/independent_check.py")
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
OMEGA = (1+math.sqrt(1.16))/2
G = .5*math.sqrt(2*math.pi*40*OMEGA/65536)
KX = OMEGA*old.X0/2
X = .05*OMEGA
FORM = 1-X**2/10+X**4/280-X**6/15120+X**8/1330560
COUPLE_TIME = 4


def pulse(H, t):
    e, u = np.linalg.eigh(H)
    return (u*np.exp(-1j*t*e))@u.T


def propagator(h, d, cutoff):
    """All initial matter columns, initially in exact mode vacuum."""
    chain = np.arange(cutoff+1)[:,None,None]
    diag = h + np.diag(G**2*d*d/OMEGA)
    raising = np.sqrt(chain[1:])*G*d[None,:,None]
    def action(psi):
        out = diag@psi + (OMEGA*chain)*psi
        out[1:] += raising*psi[:-1]
        out[:-1] += raising*psi[1:]
        return out
    psi = np.zeros((cutoff+1,len(d),len(d)), dtype=complex)
    psi[0] = np.eye(len(d))
    # Degree 20 per 1/16 time. For this material the norm never exceeds 18.
    bound = np.linalg.norm(diag,2)+OMEGA*cutoff+2*G*max(abs(d))*math.sqrt(cutoff)
    assert bound < 18
    for _ in range(16*COUPLE_TIME):
        term = psi
        total = psi.copy()
        for order in range(1,21):
            term = (-1j/(16*order))*action(term)
            total += term
        psi = total
    overlap=sum(v.conj().T@v for v in psi)
    np.testing.assert_allclose(overlap,np.eye(len(d)),atol=2e-13,rtol=0)
    return psi


def cutoff_certificate(coefficient, cutoff):
    s = abs(G)*max(coefficient)*COUPLE_TIME
    state = math.exp(s*s/2)*s**(cutoff+1)/math.sqrt(math.factorial(cutoff+1))
    # Upper bound on the omitted E[N 1_{N>cutoff}] via positive Dyson terms and a geometric series.
    first = math.exp(s*s)*(cutoff+1)*s**(2*cutoff+2)/math.factorial(cutoff+1)
    tail = first/(1-s*s/(cutoff+1))
    return dict(trace_distance=state, mean_number_error=cutoff*state+tail,
                ppt_witness_error=2*state)


def compute(cutoff=8):
    out = {}
    for name, factors in (("even", [math.cos(KX),math.cos(KX),1.]),
                          ("odd", [math.sin(KX),-math.sin(KX),0.])):
        factors = np.array(factors)*FORM
        bound = cutoff_certificate([sum(abs(factors))],cutoff)
        cases = {f"T{T}_{label}":{} for T in (.4,.7) for label in ("sham","pulse")}
        normalization = {T:0. for T in (.4,.7)}
        for flags,(mult,h,(ab,ac,bc)) in zip(old.SECTORS,old.TERMS):
            ids = [np.eye(3 if i else 1) for i in flags]
            q = [old.Q if f else np.zeros((1,1)) for f in flags]
            diagonal = np.diag(sum(factors[j]*old.kron([q[i] if i==j else ids[i]
                                        for i in range(3)]) for j in range(3)))
            H = h + old.W(1.8,.5)[0]*(ac+bc)
            torque = old.W(old.X0,1.)[1]*math.sqrt(1.8**2-old.X0**2/4)*ab
            energy,U = np.linalg.eigh(H)
            eigD = U.T@(diagonal[:,None]*U)
            delta = energy[:,None]+OMEGA-energy[None,:]
            F1 = (-1j*G*COUPLE_TIME*np.exp(-1j*(energy[:,None]+OMEGA)*COUPLE_TIME)
                  *np.exp(.5j*delta*COUPLE_TIME)*np.sinc(delta*COUPLE_TIME/(2*math.pi))*eigD)
            transition = (U@F1)@U.T
            drive = (old.kron(ids[:2]+[100*(old.H-np.diag([1.,0.,1.]))])
                      if flags[-1] else np.zeros_like(h))
            applied = pulse(H,8)@pulse(H+drive,math.pi/20)
            steps = propagator(H,diagonal,cutoff)
            for T in (.4,.7):
                initial = (U*(mult*np.exp(-energy/T)))@U.T
                normalization[T] += initial.trace()
                for label,rho in (("sham",initial),("pulse",applied@initial@applied.conj().T)):
                    data = cases[f"T{T}_{label}"]
                    def tr(op):
                        return np.trace(rho@op)
                    def add(key,value):
                        data[key] = data.get(key,0.)+float(np.real(value))
                    batched = steps@rho
                    def pair(i,j):
                        return np.trace(batched[i]@steps[j].conj().T)
                    pops = np.array([pair(n,n).real for n in range(cutoff+1)])
                    nmean = np.arange(cutoff+1)@pops
                    a = sum(math.sqrt(n)*pair(n,n-1) for n in range(1,cutoff+1))
                    a2 = sum(math.sqrt(n*(n-1))*pair(n,n-2) for n in range(2,cutoff+1))
                    add("g2_correlation_number",tr(transition.conj().T@transition))
                    add("photon_number",nmean)
                    add("nonempty_probability",sum(pops[1:]))
                    add("A_real",a.real); add("A_imag",a.imag)
                    add("A2_real",a2.real); add("A2_imag",a2.imag)
                    post=sum(m@v.conj().T for m,v in zip(batched,steps))
                    add("unloaded_torque",np.trace(torque@post))
                    unclicked=batched[0]@steps[0].conj().T
                    add("click_times_unloaded_torque",np.trace(torque@(post-unclicked)))
                    emat=np.trace((post-rho)@H).real
                    on=G**2/OMEGA*tr(np.diag(diagonal**2)).real
                    off= -G**2/OMEGA*np.trace(post@np.diag(diagonal**2)).real
                    for n in range(1,cutoff+1):
                        coherence = np.diag(batched[n]@steps[n-1].conj().T)
                        off -= 2*G*math.sqrt(n)*(diagonal@coherence).real
                    assert abs(on+off-emat-OMEGA*nmean)<2e-12*max(1,initial.trace())
                    add("mode_switch_on",on); add("mode_switch_off",off)
                    add("matter_energy_change",emat)
                    if all(flags):
                        pspin=np.trace(rho).real
                        add("all_singlet_probability",pspin)
                        m00=batched[0]@steps[0].conj().T
                        m11=batched[1]@steps[1].conj().T
                        m10=batched[1]@steps[0].conj().T
                        ppt=np.block([[m00,m10],[m10.conj().T,m11]])
                        add("all_singlet_0_1_joint_ppt_lowest_raw",np.linalg.eigvalsh(ppt)[0])
        for key,data in cases.items():
            T=float(key.split("_")[0][1:])
            for tag in data:
                data[tag]/=normalization[T]
            data["least_quadrature_variance"]=.5+data["photon_number"]-math.hypot(data["A2_real"],data["A2_imag"])
            data["after_switch_click_torque_covariance"]=(data["click_times_unloaded_torque"]
                           -data["nonempty_probability"]*data["unloaded_torque"])
            mu=data["photon_number"]
            p=data["nonempty_probability"]
            lo,hi=mu,1.
            assert p <= -math.expm1(-mu) and p/mu > -math.expm1(-hi)/hi
            for _ in range(60):
                mid=(lo+hi)/2
                if -math.expm1(-mid)/mid > p/mu:
                    lo=mid
                else:
                    hi=mid
            b=(lo+hi)/2
            data["coherent_noise_bright_intensity"]=b
            data["coherent_noise_bright_probability"]=mu/b
            assert abs(-mu/b*math.expm1(-b)-p)<1e-13
            assert abs(data["A_real"])+abs(data["A_imag"])<1e-12
        out[name]=dict(cases=cases, cutoff=cutoff, certificate=bound)
    return out


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a: compare(a[key],b[key])
    else:
        np.testing.assert_allclose(a,b,rtol=3e-10,atol=4e-12)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    p=HERE/"independent_results.json"
    data=compute()
    if parser.parse_args().check:
        compare(data,json.loads(p.read_text(encoding="utf8")))
        print("2978 sector-resolved dynamical and quantum readout audit OK")
    else:
        p.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
