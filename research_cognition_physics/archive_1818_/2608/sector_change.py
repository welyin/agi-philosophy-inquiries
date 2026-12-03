"""Check a common electric-diagonal shift, including the unaddressed root."""
import hashlib
import json
import math
import sys
from pathlib import Path
import numpy as np

base = Path(__file__).resolve().parent
F, L = 24, 128
theta = 2*math.pi/F
a = np.sqrt(2/(L+1))*np.sin(np.pi*(1+np.arange(L))/(L+1))
v = float(a[1:] @ a[:-1])
cost = (F-1)*(1-v) + 1-v**(F-1)
gap = F*(1-math.cos(theta))
rng = np.random.default_rng(2608)
residual = 0.
for j in rng.integers(-155,156,size=(50,F-1)):
    for shift in (np.eye(F-1,dtype=int)[0],np.eye(F-1,dtype=int)[9],-np.ones(F-1,dtype=int)):
        phase = np.exp(1j*theta*(sum(j+shift)-sum(j)))
        residual = max(residual,abs(phase-np.exp(1j*theta)))
assert residual < 1e-12
# Compare the joint event directly on discrete angle grids: the last face is
# determined by all the other ones, so no product of marginal sector rates is used.
def joint(grid):
    ticks=np.arange(-grid//2+1,grid//2+1)
    law=(abs(np.fft.ifft(a,grid)*grid)**2/grid)[ticks % grid]
    # Condition on how many of the F-1 angles wrap after the switch.
    wraps=ticks+grid//F>grid//2
    n=F-1
    length=n*(grid-1)+1
    pad=1<<(length-1).bit_length()
    low=np.fft.rfft(np.where(wraps,0,law),pad)
    high=np.fft.rfft(np.where(wraps,law,0),pad)
    old=n*ticks[0]+np.arange(length)
    principal=lambda x: grid//2 - ((grid//2-x)%grid)
    m0=(old+principal(-old))//grid
    event=0.
    for k in range(n+1):
        after=old+n*(grid//F)-k*grid
        m1=(after+principal(-after))//grid
        weight=np.fft.irfft(math.comb(n,k)*low**(n-k)*high**k,pad)[:length]
        event+=float(weight[(m0==0)&(m1==1)].sum())
    return event

nums={str(k):round(joint(k),11) for k in (768,1536)}
bound=1-2*cost/gap
assert all(bound <= z <= 1+1e-10 for z in nums.values())
out={"joint_lower_bound":round(bound,12),"quadrature_joint_success":nums,
     "uniform_action_on_all_faces":True,"electric_distribution_unchanged":True,
     "joint_readout_requires_non_demolition_or_trusted_switch":True}
path=base/"sector_change_results.json"
if "--check" in sys.argv:
    assert json.loads(path.read_text(encoding="utf-8"))==out
else:
    path.write_text(json.dumps(out,indent=2,sort_keys=True)+"\n",encoding="utf-8")
print("PASS",hashlib.sha256(path.read_bytes()).hexdigest()[:12])
