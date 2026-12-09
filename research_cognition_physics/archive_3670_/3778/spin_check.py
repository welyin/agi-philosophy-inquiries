"""Use --source-dir with original Fig 1E/2A .dat files, or the frozen sufficient spectra."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FILES = {'README.txt':'450557e8f89ec69b6934d6011a53b284f49af0c8064c231b51c118c0aefe2418',
         'I1_1953.dat':'b046bbe28da6c983330ed3f3ea23fc49bca5e61c184b8993027f4b7ed9920ea9',
         'I1_1827.dat':'6f436eff826ccb401350802a289c2aa9fa4421c2f95c380b5881c88c8b3cf742'}
R=13.99624555 # mu_B/h, GHz/T


def table(path):
    lines=path.read_text().splitlines()
    freq=np.fromstring(lines[2],sep=' ')
    arr=np.array([np.fromstring(l,sep=' ') for l in lines[3:] if l.strip()])
    assert arr.shape[1]==1+len(freq)
    return arr[:,0],freq,arr[:,1:]*1e12


def extract(folder):
    for name,h in FILES.items():
        assert hashlib.sha256((folder/name).read_bytes()).hexdigest()==h
    B,f,signal=table(folder/'I1_1953.dat')
    assert len(B)==101 and len(f)==2001
    f=f/1e9
    centered=signal-signal.mean(axis=1,keepdims=True)
    centered-=np.median(centered,axis=0)
    traces={}
    cells=np.where((B>=.05-1e-8)&(B<=.18+1e-8))[0]
    for width in [.15,.25,.35]:
        ridge=[]
        for i in cells:
            # 11 bins approx. 27.5 MHz; keep the lowest signed current.
            row=np.convolve(centered[i],np.ones(11)/11,mode='same')
            box=np.where(abs(f-1.84*R*B[i])<width)[0]
            ridge.append(float(f[box[np.argmin(row[box])]]))
        traces[str(width)]=ridge
    Bt,osc,sig=table(folder/'I1_1827.dat')
    ix=np.argsort(Bt);Bt=Bt[ix];sig=sig[ix]
    windows={'low':osc<261.701,'high':osc>262.099}
    assert [int(np.count_nonzero(i)) for i in windows.values()]==[6,6]
    return {'static_fields_T':B[cells].tolist(),'static_freqs_GHz':traces,
            'holdout_field_mT':Bt.tolist(),'off_resonant_current_pA':
            {k:sig[:,j].mean(axis=1).tolist() for k,j in windows.items()}}


def peak(B,current,subtract=True):
    n=round(len(B)*0.1)
    mask=np.zeros(len(B),bool);mask[:n]=mask[-n:]=True
    baseline=np.polyval(np.polyfit(B[mask],current[mask],1),B) if subtract else np.mean(current[mask])
    y=current-baseline
    j=int(np.argmax(np.abs(y)));s=np.sign(y[j]);y=y*s
    half=y[j]/2
    left=j;right=j
    while left>0 and y[left-1]>=half:left-=1
    while right<len(y)-1 and y[right+1]>=half:right+=1
    assert left>0 and right<len(y)-1
    l=B[left-1]+(B[left]-B[left-1])*(half-y[left-1])/(y[left]-y[left-1])
    r=B[right]+(B[right+1]-B[right])*(half-y[right])/(y[right+1]-y[right])
    return {'peak_mT':float(B[j]),'signed_height_pA':float(s*y[j]),'halfheight_center_mT':float((l+r)/2),
            'fwhm_mT':float(r-l),'halfheight_interval_mT':[float(l),float(r)]}


def compute(d):
    studies={}
    B=np.asarray(d['static_fields_T'])
    for w,row in d['static_freqs_GHz'].items():
        y=np.asarray(row)
        m,b=np.polyfit(B,y,1)
        m0=B@y/(B@B)
        studies[w]={'zero_intercept_g':m0/R,'free_intercept_g':m/R,'intercept_GHz':b,
                    'B5p1_free_mT':1000*(5.1-b)/m,'B5p1_zero_mT':1000*5.1/m0,
                    'free_fit_rms_GHz':float(np.sqrt(np.mean((y-m*B-b)**2)))}
    field=np.asarray(d['holdout_field_mT'])
    traces={k:np.asarray(v) for k,v in d['off_resonant_current_pA'].items()}
    traces['combined']=(traces['low']+traces['high'])/2
    raw_center=1000*5.1/(1.84*R)
    bs={k:peak(field,v) for k,v in traces.items()}
    return {'authors_zero_mT':raw_center,'gerror_only_mT':[1000*5.1/(R*g) for g in [1.86,1.82]],
            'other_reported_slopes_centers_mT':{str(g):1000*5.1/(g*R) for g in [3.30,1.31,.94]},
            'static_refits':studies,'raw_field_bin_mT':float(np.median(np.diff(field))),
            'heldout':bs,'pooled_flat_background':peak(field,traces['combined'],False),
            'pooled_minus_predicted_mT':bs['combined']['halfheight_center_mT']-raw_center}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):compare(x,y)
    else: assert np.isclose(a,b,atol=1e-8,rtol=1e-10),(a,b)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--source-dir',type=Path)
    args=parser.parse_args()
    frozen=json.loads((HERE/'spin_inputs.json').read_text(encoding='utf-8'))
    if args.source_dir:compare(extract(args.source_dir),frozen['numeric_spectra'])
    out=compute(frozen['numeric_spectra'])
    if args.check:
        compare(out,json.loads((HERE/'spin_results.json').read_text(encoding='utf-8')))
        print('3778 spin crosscheck passed')
    else: print(json.dumps(out,indent=2))