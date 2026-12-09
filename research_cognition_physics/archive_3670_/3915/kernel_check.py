"""Direct midpoint convolution of real currents, without the analytic pulse kernel."""
import numpy as np
from check import response

width=50e-9
spacing=100e-9
carrier=10e9
d={"duration_s":width,"center_delay_s":spacing,"carrier_Hz":carrier,
   "early_strength":3,"late_strength":2}
sample_count=65536
step=width/sample_count
t=(np.arange(sample_count)+0.5)*step
w=(1-np.cos(2*np.pi*t/width))/width
early=6*w*np.cos(2*np.pi*carrier*(t-width/2))
late=4*w*np.cos(2*np.pi*carrier*(t-width/2)-np.pi/2)
worst=0.
for tau in (None,1e-7):
    for f in (carrier,14.89239153e9):
        exact=response(np.array([f]),np.array([1.]),d,tau)[:,:,0]
        g=2j*np.pi*f-(0 if tau is None else 1/(2*tau))
        kernel=np.exp(g*np.arange(sample_count)*step)
        kernel[0]=.5
        for j,s in enumerate((early,late,-early,-late)):
            cnv=np.fft.ifft(np.fft.fft(kernel,2*sample_count)*
                              np.fft.fft(s,2*sample_count))[:sample_count]
            worst=max(worst,abs(exact[j,j]-step**2*(s@cnv)))
            for k,q in enumerate((early,late,-early,-late)[:j]):
                integral=np.exp(g*(j-k)*spacing)*(s@np.exp(g*t))*(q@np.exp(-g*t))*step**2
                worst=max(worst,abs(exact[j,k]-integral))
assert worst<1e-5,worst
print("3915 independent time-grid convolution agrees, maximum absolute error",worst)
