import json,subprocess,base64,sys,numpy as np,wave,os
from concurrent.futures import ThreadPoolExecutor
SR=48000
VID={'jessica':'cgSgspJ2msm6clMCkdW9','sarah':'EXAVITQu4vr4xnSDxMaL','brian':'nPczCjzI2devNBz1zQrb'}
name=sys.argv[1]
# (start, end slot, text)
L=[(0.0,1.3,"[deadpan] Eight days."),
(1.44,14.5,"[sarcastic, fast-paced] That is literally all it took for JoJo Siwa to go from lecturing TikTok about refusing to make her breakup a public spectacle to getting up on stage at Universal CityWalk on December 18th for a free holiday concert and belting out,"),
(14.86,16.9,"[mocking, fast-paced] I Will Survive at the top of her lungs."),
(16.94,21.72,"[sarcastic, fast-paced] Which TMZ obviously caught on camera and blasted all over everybody's feed."),
(34.8,37.8,"[scoffs] Like, be so serious right now."),
(37.96,44.9,"[sarcastic, fast-paced] Nobody just accidentally stumbles into the ultimate breakup anthem three weeks after dumping their boyfriend of nearly a year and a half,"),
(44.96,54.8,"[sarcastic, fast-paced] especially when they follow it right up with their OWN song, Choose Your Fighter, and basically hand every single tabloid a gift-wrapped holiday headline on a silver platter."),
(55.0,59.75,"[dry, sarcastic, fast-paced] Honestly, JoJo might be the only celebrity alive who can tell the internet to mind its business.")]
def rd(p):
    r=subprocess.run(['ffmpeg','-v','error','-i',p,'-f','f32le','-ac','2','-ar',str(SR),'-'],capture_output=True,check=True).stdout
    return np.frombuffer(r,np.float32).reshape(-1,2).copy()
def gen(i,k):
    s,e,t=L[i]; p=f'{name}_v3_{i}_{k}.mp3'
    if i!=2 and os.path.exists(p):   # reuse finished takes
        x=rd(p); kk=np.where(np.abs(x).max(1)>.012)[0]
        return x[max(0,kk[0]-480):kk[-1]+2400],[],kk[0]/SR
    body={"model_id":"eleven_v3","text":t,"seed":100+k,"voice_settings":{"stability":0.5,"similarity_boost":.75,"speed":1.2}}
    if i==2:   # v3 is too slow for this 2 s slot: use v2 with exaggerated style
        body={"model_id":"eleven_multilingual_v2","text":"\"I Will Survive\"... at the top of her LUNGS!","seed":200+k,"previous_text":"she said, rolling her eyes, dripping with sarcasm:","voice_settings":{"stability":.25,"similarity_boost":.75,"style":.7,"speed":1.12}}
    r=subprocess.run(['curl','-sS',f'https://api.elevenlabs.io/v1/text-to-speech/{VID[name]}/with-timestamps?output_format=mp3_44100_128','-H','Content-Type: application/json','-d',json.dumps(body)],capture_output=True,text=True).stdout
    j=json.loads(r)
    if 'audio_base64' not in j: raise SystemExit(r[:400])
    p=f'{name}_v3_{i}_{k}.mp3'; open(p,'wb').write(base64.b64decode(j['audio_base64']))
    al=j['alignment']; words=[];cur='';st=0;tag=0
    for c,a in zip(al['characters'],al['character_start_times_seconds']):
        if c in '[]': tag=c=='['; continue
        if tag: continue
        if c==' ': words.append((st,cur)) if cur else None;cur=''
        else:
            if not cur: st=a
            cur+=c
    words.append((st,cur))
    x=rd(p); en=np.abs(x).max(1); k=np.where(en>.012)[0]
    return x[max(0,k[0]-480):k[-1]+2400],words,k[0]/SR
def tighten(x,target):
    """Shorten inner pauses (never below 0.09 s) until x is target samples long."""
    hop=240; n=len(x)//hop
    lv=np.abs(x[:n*hop]).max(1).reshape(n,hop).max(1); quiet=lv<.02
    keep=np.ones(len(x),bool); need=len(x)-int(target); i=0; runs=[]
    while i<n:
        if quiet[i]:
            j=i
            while j<n and quiet[j]: j+=1
            spare=(j-i)*hop-int(.09*SR)
            if spare>0 and i>0: runs.append((i,j,spare))
            i=j
        else: i+=1
    tot=sum(r[2] for r in runs)
    if need>0 and tot>0:
        q=min(1,need/tot)
        for i,j,sp in runs:
            c=int(sp*q); m=(i+j)*hop//2; keep[m-c//2:m-c//2+c]=False
    return x[keep],np.cumsum(keep)
def fit(i):
    s,e,t=L[i]; best=None; info=[]
    for k in range(3):
        x,w,off=gen(i,k); d=len(x)/SR/(e-s)
        y,m=tighten(x,(e-s)*SR); r=len(y)/SR/(e-s); info.append((round(d,2),round(r,2)))
        if best is None or r<best[0]-.01: best=(r,y,m,w,off)
        if r<=1.03: break
    r,x,m,w,off=best; f=max(1,r)
    if f>1:
        open('_t%d.raw'%i,'wb').write(x.astype(np.float32).tobytes())
        o=subprocess.run(['ffmpeg','-v','error','-f','f32le','-ar',str(SR),'-ac','2','-i','_t%d.raw'%i,'-af',f'atempo={f}','-f','f32le','-'],capture_output=True).stdout
        x=np.frombuffer(o,np.float32).reshape(-1,2).copy()
    print(i,'takes (raw, tightened)',info,f'tempo {f:.2f} ends {s+len(x)/SR:.2f} / {e}',flush=True)
    at=lambda a:m[min(len(m)-1,max(0,int((a-off)*SR)))]/SR/f
    return x,[(round(float(s+at(a)),2),c) for a,c in w]
with ThreadPoolExecutor(2) as ex: R=list(ex.map(fit,range(len(L))))
N=60*SR
def pad(a): 
    o=np.zeros((N,2),np.float32); n=min(N,len(a)); o[:n]=a[:n]; return o
orig=pad(rd('orig.wav')); ins=pad(rd('instrumental.mp3')); voc=pad(rd('vocals.mp3'))
seg=slice(24*SR,30*SR); a=orig[seg].mean(1); b=(ins+voc)[seg].mean(1)
c=np.fft.irfft(np.fft.rfft(a,2*len(a))*np.conj(np.fft.rfft(b,2*len(b)))); lag=int(np.argmax(c)); lag=lag-len(c) if lag>len(c)//2 else lag
print('stem lag samples',lag); ins=np.roll(ins,lag,0); voc=np.roll(voc,lag,0)
rms=lambda z:np.sqrt((z**2).mean())
tr=np.interp(np.arange(N)/SR,[21.78,21.9,34.6,34.74],[0,1,1,0])[:,None].astype(np.float32)   # concert stretch keeps original audio
bg=ins*(1-tr)+orig*tr
v=np.zeros((N,2),np.float32); ts=[]
for (s,e,t),(x,w) in zip(L,R):
    i=int(s*SR); n=min(len(x),N-i); v[i:i+n]+=x[:n]; ts+=w
act=lambda z:z[np.abs(z).max(1)>.02]
v*=rms(act(voc[37*SR:59*SR]))/rms(act(v))
wh=rd('../whoosh.wav')
for c in [1.90,8.85,12.53,14.30,16.87,22.00,35.13,37.83,41.67,45.00,49.80,54.93]:
    i=int((c-.28)*SR); bg[i:i+len(wh)]+=wh[:N-i]
m=bg+v; print('levels bg/voice dB',20*np.log10(rms(bg[37*SR:59*SR])),20*np.log10(rms(v[37*SR:59*SR])),'peak',np.abs(m).max())
m.astype(np.float32).tofile('mix.raw'); v.astype(np.float32).tofile('v.raw')
subprocess.run(f'ffmpeg -v error -f f32le -ar {SR} -ac 2 -i mix.raw -af alimiter=limit=0.95:level=0 -c:a aac -b:a 192k {name}_sarc_mix.m4a -y; ffmpeg -v error -f f32le -ar {SR} -ac 2 -i v.raw -b:a 192k {name}_sarc_voice_only.mp3 -y',shell=True)
print([w for w in ts if 14<w[0]<17.5 or 8.5<w[0]<9.8 or 48<w[0]<50])
