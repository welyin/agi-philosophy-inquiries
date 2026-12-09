"""Two local path observables with finite splitters and retained movable hinges."""
import json
import math
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
I=np.eye(2)
X=np.array([[0,1],[1,0]])
Y=np.array([[0,-1j],[1j,0]])
Z=np.diag([1.,-1.])
PAULI=(X,Y,Z)


def unitary(h,t):
    e,b=np.linalg.eigh(h)
    return (b*np.exp(-1j*t*e))@b.conj().T


def matrix(direction):
    return sum(a*b for a,b in zip(direction,PAULI))


def run():
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    geom=json.loads((HERE/cfg["parent"]).read_text(encoding="utf8"))
    l0=geom["outer_length"]*np.sqrt(8/3)
    offset=cfg["detent_offset"]
    f=geom["quantum_energy_times_length"]*offset/(l0*l0-offset**2)
    h,j=cfg["tunneling"],cfg["differential_spring"]*offset**2
    omega=cfg["splitter"]
    id4=np.eye(4)
    optical_x=np.kron(X,I)+np.kron(I,X)
    dark=-h*optical_x-j*np.kron(Z,Z)
    za,zb=np.kron(Z,I),np.kron(I,Z)
    # Storage order is optical occupancy followed by the two signs of length.
    blocks=[dark-f*(a*za+b*zb) for a,b in ((0,0),(0,1),(1,0),(1,1))]
    free=np.zeros((16,16))
    for p,b in enumerate(blocks):
        free[p*4:(p+1)*4,p*4:(p+1)*4]=b
    psi=np.zeros(16)
    psi[:4]=.5
    initial=unitary(free+omega*np.kron(optical_x,id4),np.pi/(4*omega))@psi
    time=cfg["free_times_in_local_periods"][-1]*np.pi/h
    def propagate(t):
        out=np.zeros((16,16),complex)
        for p,b in enumerate(blocks):
            out[p*4:(p+1)*4,p*4:(p+1)*4]=unitary(b,t)
        return out
    half=propagate(time/2)
    middle=half@initial
    final=half@middle
    state=np.outer(final,final.conj())
    mstate=np.outer(middle,middle.conj())
    # Nonselective Z measurements on both hinges, keeping both optical paths.
    keep=np.equal.outer(np.arange(16)%4,np.arange(16)%4)
    measured=half@(keep*mstate)@half.conj().T
    def light(full):
        return np.einsum("aibi->ab",full.reshape(4,4,4,4))
    reduced=light(state)
    assert np.max(abs(light(state*keep)-reduced))<1.e-13
    zz=np.kron(np.kron(Z,Z),id4)
    axes=[np.array([-1.,1.,1.])/np.sqrt(3),np.array([1.,2.,-1.])/np.sqrt(6)]
    assert abs(axes[0]@axes[1])<1.e-15
    rows=[]
    for axis in axes:
        a=matrix(axis)
        observable=np.kron(a,a)
        truth=np.trace(reduced@observable).real
        phi=np.arctan2(-axis[0],axis[1])
        duration=np.arccos(axis[2])/(2*omega)
        local=omega*(np.cos(phi)*X+np.sin(phi)*Y)
        b=unitary(local,duration)
        assert np.max(abs(b.conj().T@Z@b-a))<1.e-14
        actual=unitary(free+np.kron(np.kron(local,I)+np.kron(I,local),id4),duration)
        measured_zz=actual.conj().T@zz@actual
        read=np.trace(state@measured_zz).real
        measured_read=np.trace(measured@measured_zz).real
        # This is a bound on the measurement operator, independent of input state.
        observed_opdist=np.linalg.norm(measured_zz-np.kron(observable,id4),2)
        bound=2*f*duration
        assert abs(read-truth)<=observed_opdist and observed_opdist<bound
        rows.append({"axis":axis.tolist(),"analyzer_phase":phi,"analyzer_time":duration,
                     "ideal_correlation":truth,"actual_finite_read":read,
                     "operator_error":observed_opdist,"analytic_error_upper":bound,
                     "middle_angles_read_then_discard":measured_read})
    correl=np.array([[np.trace(reduced@np.kron(a,b)).real for b in PAULI] for a in PAULI])
    sing=np.linalg.svd(correl,compute_uv=False)
    obs=sum(x["actual_finite_read"] for x in rows)
    bound=sum(x["analytic_error_upper"] for x in rows)
    n=5000
    sampling=2*np.sqrt(np.log(100)/n)
    assert obs-bound-sampling>1
    return {"storage_time":time,"per_node_hinge_light_force":f,"settings":rows,
            "ideal_two_setting_sum":sum(x["ideal_correlation"] for x in rows),
            "actual_sum":obs,"state_independent_analyzer_budget":bound,
            "actual_sum_midpoint_hinge_measurement":sum(x["middle_angles_read_then_discard"] for x in rows),
            "runs_per_setting":n,"one_sided_99_percent_sampling_allowance":sampling,
            "separable_measured_threshold_with_sampling":1+bound+sampling,
            "ideal_white_noise_fraction_till_this_witness_is_zero":1-1/sum(x["ideal_correlation"] for x in rows),
            "max_ideal_two_setting_CHSH":2*np.hypot(*sing[:2])}


def agree(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: agree(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b): agree(x,y)
    else:
        assert math.isclose(a,b,rel_tol=2.e-8,abs_tol=3.e-11),(a,b)


if __name__=="__main__":
    out=run()
    path=HERE/"independent_results.json"
    if "--check" in sys.argv:
        agree(out,json.loads(path.read_text(encoding="utf8")))
        print("3434 local two-setting finite optical witness and persistent hinge loads verified.")
    else:
        path.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf8")
