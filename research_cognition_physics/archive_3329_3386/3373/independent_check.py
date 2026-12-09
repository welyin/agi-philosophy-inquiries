"""A torsional mode resolves the physical antisymmetric member of an x-edge pair."""
from pathlib import Path
import json
import math
import sys
import numpy as np

ROOT=Path(__file__).resolve().parent


def setup():
    cfg=json.loads((ROOT/"inputs.json").read_text(encoding="utf8"))
    c=cfg["c"]
    x=np.array([[0,1],[1,0]],complex)
    z=np.diag([1.,-1.])
    b=c*x+math.sqrt(1-c*c)*z
    return cfg,(1j*x,1j*b,x@b)


def assemble(theta,k):
    c,gates=setup()
    length,d,alpha,beta,det=(c[key] for key in ("park_to_high_center","high_pair_spacing",
                            "alpha","beta","detuning"))
    radius_sq=length**2+d*d/4
    # x doublet lies in xy; the dipoles stay normal to that plane.
    paths=np.array([(1-sign*length*d*math.sin(theta)/radius_sq)**(-1.5) for sign in [1,-1]])
    plus,minus=paths.mean(),(paths[0]-paths[1])/2
    B=np.concatenate([(plus if j==0 else 1)*(alpha*np.eye(2)+beta*np.exp(-1j*k[j])*g)
                      for j,g in enumerate(gates)]+[minus*(alpha*np.eye(2)-beta*np.exp(-1j*k[0])*gates[0])])
    return np.block([[np.zeros((2,2)),B.conj().T],[B,np.diag([det]*6+[-det]*2)]])


def oscillator_check(k,bright,energy,strength,sigma,levels):
    det=setup()[0]["detuning"]
    freq=energy+det
    n=np.arange(levels)
    qhat=np.diag(np.sqrt(n[1:]),1)
    theta,rot=np.linalg.eigh(sigma*(qhat+qhat.T))
    # Work in the angle-quadrature basis for exact finite-source radial matrix elements.
    material=np.zeros((levels*10,levels*10),complex)
    for j,value in enumerate(theta):
        material[10*j:10*j+10,10*j:10*j+10]=assemble(value,k)
    spring=np.kron(rot.T@np.diag(n*freq)@rot,np.eye(10))
    eig,states=np.linalg.eigh(material+spring)
    initial=np.kron(rot[0],bright)
    time=math.pi/(2*sigma*math.sqrt(strength))
    final=states@(np.exp(-1j*time*eig)*(states.conj().T@initial))
    projection=(rot@final.reshape(levels,10))
    bare=np.kron(np.eye(levels),assemble(0.,k))
    def diff(a):
        return (np.vdot(final,a@final)-np.vdot(initial,a@initial)).real
    changes=np.array([diff(spring),diff(bare),diff(material-bare)])
    assert abs(sum(changes))<4e-12
    return {"time":time,"ph1_and_anti_x":sum(abs(projection[1,8:])**2),
            "all_anti_x":np.sum(abs(projection[:,8:])**2),
            "top_oscillator_population":sum(abs(projection[-1])**2),
            "torsion_bare_material_coupling_energy_changes":changes.tolist()}


def calculate():
    cfg,gates=setup()
    k=np.array([math.pi/2,cfg["ky"],cfg["kz"]])
    h=assemble(0.,k)
    values,modes=np.linalg.eigh(h[:8,:8])
    i=1
    energy,bright=values[i],np.r_[modes[:,i],0.,0.]
    a,b,d,length=(cfg[n] for n in ["alpha","beta","high_pair_spacing","park_to_high_center"])
    coefficient=1.5*length*d/(length*length+d*d/4)
    normalized=coefficient*(a*np.eye(2)-b*np.exp(-1j*k[0])*gates[0])
    strength=np.linalg.norm(normalized@bright[:2])**2
    deriv=(assemble(1e-5,k)-assemble(-1e-5,k))/2e-5
    np.testing.assert_allclose(deriv[8:,:2],normalized,atol=1e-11)
    assert abs(np.vdot(bright,deriv@bright))<1e-11
    det=cfg["detuning"]
    finite={}
    for phi in [.03,.08]:
        new,vecs=np.linalg.eigh(assemble(phi,k))
        # Resolve the reference bright preparation in all ten energy eigenstates after rotation.
        weights=abs(vecs.conj().T@bright)**2
        finite[str(phi)]={"two_lowest_lines":new[:2].tolist(),"overlap_on_lowest_pair":sum(weights[:2])}
    trials=[oscillator_check(k,bright,energy,strength,.012,n) for n in (6,9)]
    assert abs(trials[0]["ph1_and_anti_x"]-trials[1]["ph1_and_anti_x"])<2e-8
    return {"initial_k":k.tolist(),"initial_even_manifold_line":energy,"spontaneous_torsion_frequency":energy+det,
            "angular_slope":coefficient,"square_torque_to_odd_x_pair":strength,
            "full_static_rotations":finite,"torsion_angle_zpf":.012,"finite_source":trials}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    elif isinstance(a,list) and a and isinstance(a[0],dict):
        for x,y in zip(a,b,strict=True):
            compare(x,y)
    else:
        np.testing.assert_allclose(a,b,rtol=4e-8,atol=3e-11)


if __name__=="__main__":
    value=calculate()
    p=ROOT/"independent_results.json"
    if "--check" in sys.argv:
        compare(value,json.loads(p.read_text(encoding="utf8")))
        print("3373 displaced internal dipoles, antisymmetric spectral line and torsional energy verified")
    else:
        p.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n",encoding="utf8")
