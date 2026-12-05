import json
import sys
from pathlib import Path
import numpy as np


def run():
    p=Path(__file__).resolve().parent
    q=json.loads((p/"inputs.json").read_text(encoding="utf8"))
    row=json.loads((p/q["spectral_fit"]).read_text(encoding="utf8"))["same_two_tensor_mixed_type_I_and_II"][q["case"]]
    low=row["low"]
    m=np.array(low["masses_eV"])
    target=next(v for k,v in low.items() if "bb" in k.lower() and isinstance(v,float))
    angles=row["low_ratio_A13_solar_atmospheric"]
    t=[np.arcsin(np.sqrt(angles[2])),np.arcsin(np.sqrt(angles[3])),np.arcsin(np.sqrt(angles[1]))/2]
    v=np.eye(3,dtype=complex)
    for (i,j),a,z in [((0,1),t[0],1),((0,2),t[2],np.exp(-1j*np.deg2rad(low["delta_deg"]))),((1,2),t[1],1)]:
        vrow=np.eye(3,dtype=complex)
        vrow[i,i]=vrow[j,j]=np.cos(a)
        vrow[i,j]=np.sin(a)*z
        vrow[j,i]=-np.sin(a)*np.conjugate(z)
        v=vrow@v
    need=target/np.dot(abs(v[0])**2,m)
    la=need*m*np.exp(-2j*np.angle(v[0]))
    ma=np.diag(la.conj()); md=np.diag(m*np.sqrt(1-need**2))
    mass=np.block([[ma,md],[md,-ma.conj()]])
    rot=np.eye(6,dtype=complex);rot[:3,:3]=v
    mass=rot.conj()@mass@rot.conj().T
    h=mass.conj().T@mass
    z=.005
    resolvent=np.linalg.inv(z*np.eye(6)+h)
    expected=v@np.diag(1/(z+m*m))@v.conj().T
    np.testing.assert_allclose(resolvent[:3,:3],expected,atol=1e-13)
    np.testing.assert_allclose(np.linalg.svd(mass[:3,3:],compute_uv=False)[::-1],m*np.sqrt(1-need**2))
    np.testing.assert_allclose(abs(mass[0,0]),target,atol=1e-16)
    return dict(effective_ee_abs_eV=float(abs(mass[0,0])),ordered_six_masses_eV=np.linalg.svd(mass,compute_uv=False)[::-1].tolist(),
                left_normal_kernel_error=float(np.max(abs(resolvent[:3,:3]-expected))))


if __name__=="__main__":
    d=run()
    f=Path(__file__).resolve().parent/"independent_results.json"
    if "--check" in sys.argv:
        old=json.loads(f.read_text(encoding="utf8"))
        for k in d:np.testing.assert_allclose(d[k],old[k],rtol=1e-12,atol=1e-12)
    else:f.write_text(json.dumps(d,indent=2)+"\n",encoding="utf8")
    print("2830 independent: charged-basis six-state masses, left propagator and off-diagonal singular values")
