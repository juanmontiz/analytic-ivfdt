import numpy as np, warnings
# Result 2026-10-22 (500 series each): T=176 band-passed white noise 0.12, T=232 0.58, T=1200 1.00.
from scipy.signal import butter, sosfiltfilt
from statsmodels.tsa.stattools import adfuller
warnings.filterwarnings('ignore')
rng=np.random.default_rng(0); TR=0.72
sos=butter(2,[0.008,0.08],btype='band',fs=1/TR,output='sos')
for T in (176,232,1200):
  for kind in ('white','bp_white','rw','bp_rw'):
    hits=0;n=500
    for _ in range(n):
      x=rng.standard_normal(T)
      if 'rw' in kind: x=np.cumsum(x)
      if kind.startswith('bp'):
        x=x-np.polyval(np.polyfit(np.arange(T),x,1),np.arange(T)); x=sosfiltfilt(sos,x)
      hits+=adfuller(x,regression='c',autolag='AIC')[1]<0.05
    print(T,kind,hits/n)
