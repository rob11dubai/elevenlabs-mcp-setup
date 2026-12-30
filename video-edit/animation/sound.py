import numpy as np,wave
SR=48000;N=10*SR;t=np.arange(N)/SR;r=np.random.default_rng(4)
def bp(x,lo,hi):
    F=np.fft.rfft(x);f=np.fft.rfftfreq(len(x),1/SR);return np.fft.irfft(F*np.exp(-(lo/np.maximum(f,1))**2)*np.exp(-(f/hi)**2),len(x))
n=lambda x:x/np.abs(x).max()
out=np.zeros((N,2))
for c in(0,1): out[:,c]+=.20*n(bp(r.normal(size=N),120,480))*(.65+.35*np.sin(t*1.1+c*.7))+.05*n(bp(r.normal(size=N),500,900))*(.5+.5*np.sin(t*.8+c))
fire=.05*n(bp(r.normal(size=N),200,1500))
for p in r.uniform(0,9.9,90):
    i=int(p*SR);L=min(N-i,int(r.uniform(.003,.012)*SR));fire[i:i+L]+=r.uniform(.05,.22)*r.normal(size=L)*np.exp(-np.arange(L)/(L/4))*.5
out+=fire[:,None]
k=np.where(t<5.3,t,5.3+(np.clip(t-5.3,0,1.6)-np.clip(t-5.3,0,1.6)**2/3.2));ph=k*150/62
for q in range(1,int(ph[-1])+1):
    i=int(np.searchsorted(ph,q-.35));L=int(.17*SR);x=n(bp(r.normal(size=L),500,2600))*np.sin(np.linspace(0,np.pi,L))**2*(.5+.5*r.random(L));out[i:i+L]+=.17*x[:,None]
for q in(3.3,3.75,4.6):
    i=int(q*SR);L=int(.26*SR);u=np.arange(L)/SR;f=620-500*u;x=np.sign(np.sin(2*np.pi*np.cumsum(f)/SR))*(.6+.4*np.sin(2*np.pi*75*u))*np.sin(np.linspace(0,np.pi,L));out[i:i+L]+=.035*n(bp(x,500,1900))[:,None]
for a,f in((.16,73.4),(.10,110),(.07,146.8),(.05,174.6)): out+=(a*np.sin(2*np.pi*f*t+.4*np.sin(t*2))*np.clip((t-5.5)/2.2,0,1)**2)[:,None]
u=np.maximum(t-7.2,0);out+=(.3*np.sin(2*np.pi*(46*u+9*(1-np.exp(-u*9))))*np.exp(-u*2)*(t>7.2))[:,None]
out*=np.minimum(1,np.minimum(t/.8,(10-t)/.7))[:,None];out*=.8/np.abs(out).max()
w=wave.open('s.wav','wb');w.setnchannels(2);w.setsampwidth(2);w.setframerate(SR);w.writeframes((out*32767).astype('<i2').tobytes())
