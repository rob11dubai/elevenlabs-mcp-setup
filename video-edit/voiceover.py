import json,subprocess,base64,sys,numpy as np,wave,os
from concurrent.futures import ThreadPoolExecutor
SR=48000
VID={'jessica':'cgSgspJ2msm6clMCkdW9','sarah':'EXAVITQu4vr4xnSDxMaL','brian':'nPczCjzI2devNBz1zQrb'}
name=sys.argv[1]
# (start, end slot, text)
L=[(0.0,1.25,"Eight days."),
(1.44,14.5,"That is literally all it took for JoJo Siwa to go from lecturing TikTok about refusing to make her breakup a public spectacle, to getting up on stage at Universal CityWalk on December 18th for a free holiday concert, and belting out,"),
(14.86,16.9,"\"I Will Survive\" at the top of her lungs."),
(16.94,21.72,"Which TMZ obviously caught on camera and blasted all over everybody's feed."),
(34.8,37.8,"Like, be so serious right now."),
(37.96,44.9,"Nobody just accidentally stumbles into the ultimate breakup anthem three weeks after dumping their boyfriend of nearly a year and a half,"),
(44.96,54.8,"especially when they follow it right up with their own song, Choose Your Fighter, and basically hand every single tabloid a gift-wrapped holiday headline on a silver platter."),
(55.0,59.8,"Honestly, JoJo might be the only celebrity alive who can tell the internet to mind its business.")]
def rd(p):
    r=subprocess.run(['ffmpeg','-v','error','-i',p,'-f','f32le','-ac','2','-ar',str(SR),'-'],capture_output=True,check=True).stdout
    return np.frombuffer(r,np.float32).reshape(-1,2).copy()
def gen(i,speed=1.0):
    s,e,t=L[i]
    body={"model_id":"eleven_multilingual_v2","text":t,"voice_settings":{"stability":.4,"similarity_boost":.75,"style":.25,"speed":speed}}
    if i: body["previous_text"]=L[i-1][2]
    if i<len(L)-1: body["next_text"]=L[i+1][2]
    r=subprocess.run(['curl','-sS',f'https://api.elevenlabs.io/v1/text-to-speech/{VID[name]}/with-timestamps?output_format=mp3_44100_128','-H','Content-Type: application/json','-d',json.dumps(body)],capture_output=True,text=True).stdout
    j=json.loads(r)
    if 'audio_base64' not in j: raise SystemExit(r[:400])
    p=f'{name}_{i}.mp3'; open(p,'wb').write(base64.b64decode(j['audio_base64']))
    al=j['alignment']; words=[];cur='';st=0
    for c,a in zip(al['characters'],al['character_start_times_seconds']):
        if c==' ': words.append((st,cur));cur=''
        else:
            if not cur: st=a
            cur+=c
    words.append((st,cur))
    x=rd(p); en=np.abs(x).max(1); k=np.where(en>.012)[0]
    return x[max(0,k[0]-480):k[-1]+2400],words,k[0]/SR
def fit(i):
    s,e,t=L[i]; x,w,off=gen(i); d=len(x)/SR; r=d/(e-s)
    if r>1.08 or r<.9:                      # let the model speak faster/slower first
        y=gen(i,round(min(1.2,max(.85,r)),2)); r2=len(y[0])/SR/(e-s)
        if (r2>1.05 and r<=1) or abs(r2-1)>abs(r-1): r2=r
        else: x,w,off=y
        d=len(x)/SR
    else: r2=r
    f=min(1.18,max(.92,r2)) if (r2>1 or r2<.95) else 1
    if f!=1:
        open('_t%d.raw'%i,'wb').write(x.astype(np.float32).tobytes())
        o=subprocess.run(['ffmpeg','-v','error','-f','f32le','-ar',str(SR),'-ac','2','-i','_t%d.raw'%i,'-af',f'atempo={f}','-f','f32le','-'],capture_output=True).stdout
        x=np.frombuffer(o,np.float32).reshape(-1,2).copy()
    print(f'{i} slot {e-s:.2f}s raw ratio {r:.2f} -> {r2:.2f} tempo {f:.2f} ends {s+len(x)/SR:.2f} (slot end {e})',flush=True)
    return x,[(round(s+(a-off)/f,2),c) for a,c in w]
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
subprocess.run(f'ffmpeg -v error -f f32le -ar {SR} -ac 2 -i mix.raw -af alimiter=limit=0.95:level=0 -c:a aac -b:a 192k {name}_mix.m4a -y; ffmpeg -v error -f f32le -ar {SR} -ac 2 -i v.raw -b:a 192k {name}_voice_only.mp3 -y',shell=True)
print([w for w in ts if 14<w[0]<17.5 or 8.5<w[0]<9.8 or 48<w[0]<50])
