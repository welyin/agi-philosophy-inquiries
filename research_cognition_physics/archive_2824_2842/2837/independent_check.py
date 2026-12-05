import json
import math
from pathlib import Path
import sys

import numpy as np


def run():
    q=Path(__file__).resolve().parent
    c=json.loads((q/"inputs.json").read_text(encoding="utf8"))
    r=json.loads((q/c["neutral_fit"]).read_text(encoding="utf8"))["minimum_worst_majorana_fraction"]
    m=np.array(json.loads((q/c["masses"]).read_text(encoding="utf8"))["light_neutral_masses_eV"])
    phase=np.exp(1j*np.array([.21,1.04,-.61]))
    L=r*np.diag(m*phase)
    D=np.diag(m*np.sqrt(1-r*r))
    def M(x,kind):
        return np.block([[x*x*L.conj(),x*D],[x*D,-(x*x if kind else 1)*L]])
    np.testing.assert_allclose(M(1,0),M(1,1))
    # Centered finite difference is exact for the underlying quadratics.
    h=.125
    table=[]
    for k in (0,1):
        y=(M(1+h,k)-M(1-h,k))/(2*h)
        unitary=np.exp(2j*np.pi*np.outer(range(6),range(6))/6)/np.sqrt(6)
        y=unitary.T@y@unitary
        table.append(float(np.linalg.norm(y)**2/(2*np.dot(m,m))))
    np.testing.assert_allclose(table,[1+r*r,1+3*r*r],atol=2e-14)
    vals0=np.linalg.svd(M(.5,0),compute_uv=False)
    vals1=np.linalg.svd(M(.5,1),compute_uv=False)
    assert min(abs(vals0[:,None]-vals1[None,:]).ravel())>1e-6
    return dict(inclusive_width_ratios_from_full_matrix=table,half_background_mass_spectra_eV=[vals0.tolist(),vals1.tolist()])


if __name__=="__main__":
    d=run();f=Path(__file__).resolve().parent/"independent_results.json"
    if "--check" in sys.argv:
        old=json.loads(f.read_text(encoding="utf8"))
        for k in d:np.testing.assert_allclose(d[k],old[k],rtol=3e-12,atol=1e-15)
    else:f.write_text(json.dumps(d,indent=2)+"\n",encoding="utf8")
    print("2837 independent: differentiate full charged-basis mass operators, inclusive trace and six poles")
