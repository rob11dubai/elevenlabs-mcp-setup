"""Glow, grain, sound and encode. Usage: python post.py FRAMES_DIR OUT.mp4"""
import cv2,sys,glob,subprocess,wave,numpy as np
fs=sorted(glob.glob(sys.argv[1]+'/*.png'));W,H=1280,720;r=np.random.default_rng(2);n=len(fs);SR=48000;N=int(n/24*SR);t=np.arange(N)/SR
def bp(x,lo,hi):
    F=np.fft.rfft(x);f=np.fft.rfftfreq(len(x),1/SR);return np.fft.irfft(F*np.exp(-(lo/np.maximum(f,1))**2)*np.exp(-(f/hi)**2),len(x))
nz=lambda x:x/np.abs(x).max()
a=np.stack([.10*nz(bp(r.normal(size=N),70,260))+.035*nz(bp(r.normal(size=N),250,1200))*(.7+.3*np.sin(t*3)) for _ in(0,1)],1)
for p in r.uniform(.1,n/24-.1,26):
    i=int(p*SR);L=min(N-i,int(r.uniform(.002,.009)*SR));a[i:i+L]+=(r.uniform(.04,.2)*r.normal(size=L)*np.exp(-np.arange(L)/(L/4)))[:,None]
a*=np.minimum(1,np.minimum(t/.4,(n/24-t)/.4))[:,None];a*=.5/np.abs(a).max()
w=wave.open('c.wav','wb');w.setnchannels(2);w.setsampwidth(2);w.setframerate(SR);w.writeframes((a*32767).astype('<i2').tobytes())
p=subprocess.Popen(f'ffmpeg -v error -y -f rawvideo -pix_fmt bgr24 -s {W}x{H} -r 24 -i - -i c.wav -c:v libx264 -preset slow -crf 15 -pix_fmt yuv420p -c:a aac -b:a 192k -shortest -movflags +faststart {sys.argv[2]}'.split(),stdin=subprocess.PIPE)
for k,f in enumerate(fs):
    im=cv2.resize(cv2.imread(f,cv2.IMREAD_UNCHANGED)[...,:3].astype(np.float32)/65535,(W,H),interpolation=cv2.INTER_LANCZOS4).clip(0,1)
    im=(im+.35*(im-cv2.GaussianBlur(im,(0,0),1.1))).clip(0,1);hi=im*np.clip((im.max(2,keepdims=True)-.72)/.28,0,1)
    g=sum(q*cv2.GaussianBlur(hi,(0,0),s) for s,q in((6,.22),(28,.30),(90,.55)))*np.array([.42,.72,1.],np.float32)
    im=1-(1-im)*(1-g.clip(0,1));im+=r.normal(size=(H,W,1)).astype(np.float32)*.011
    im*=min(1,(k+1)/8);p.stdin.write((im.clip(0,1)*255+.5).astype(np.uint8).tobytes())
p.stdin.close();p.wait()
