from PIL import Image,ImageDraw,ImageFont,ImageFilter
import numpy as np,math
W,H=1500,2100
T1=("Luna plena surgente accende candelam unam et pone eam ad fenestram septentrionalem. Collige folia salicis tria et radicem mandragorae sub nive latentem. Noli loqui dum flamma tremit nam ventus nomen tuum audiet. "*4).split()
T2=("Aqua de fonte veteri in vas vitreum infundatur et sal in circulo spargatur. Ter circumi ignem contra solem et verba matris tuae memento. Quod ustum est redibit quod tacet cantabit. "*4).split()
def page(name,words,seed,cap,diag):
    r=np.random.default_rng(seed)
    def ns(s,a):
        n=Image.fromarray((r.random((H//s+2,W//s+2))*255).astype('uint8')).resize((W,H),3);return (np.asarray(n)/255.-.5)*a
    base=np.array([214,186,136.])[None,None]*(1+ns(300,.16)+ns(80,.05)+ns(12,.05)+ns(3,.05))[...,None]
    y,x=np.mgrid[0:H,0:W];e=np.minimum(np.minimum(x,W-x),np.minimum(y,H-y))/170.;base*=(1-.5*np.exp(-e*(1+ns(60,1.4))))[...,None]*np.array([1,1,1.])
    for _ in range(9):
        cx,cy,q=r.integers(0,W),r.integers(0,H),r.integers(15,90);d=np.hypot(x-cx,y-cy);base*=(1-.16*np.exp(-((d-q)/9)**2)-.07*(d<q))[...,None]
    ink=Image.new('L',(W,H),0);red=Image.new('L',(W,H),0);d=ImageDraw.Draw(ink);dr=ImageDraw.Draw(red)
    f=ImageFont.truetype('goth.ttf',74);F=ImageFont.truetype('goth.ttf',330);h=ImageFont.truetype('goth.ttf',118)
    x0,x1,yy=190,1320,360;dr.text((x0,190),"De Igne" if diag else "De Luna",font=h,fill=255)
    dr.text((x0,yy-10),cap,font=F,fill=255);i=0
    while yy<1830:
        lx=x0+(330 if yy<700 else 0);line=[]
        if diag and 860<yy<1500: yy+=92;continue
        while i<len(words) and d.textlength(' '.join(line+[words[i]]),font=f)<x1-lx: line.append(words[i]);i+=1
        if not line:break
        gap=(x1-lx-sum(d.textlength(w,font=f) for w in line))/max(1,len(line)-1);X=lx
        for w in line:
            d.text((X,yy+r.normal()*1.5),w,font=f,fill=int(r.uniform(185,255)));X+=d.textlength(w,font=f)+gap
        yy+=92
    if diag:
        c=(755,1180)
        for q,w in((290,7),(265,3),(150,5)): d.ellipse([c[0]-q,c[1]-q,c[0]+q,c[1]+q],outline=235,width=w)
        P=[(c[0]+265*math.sin(k*2*math.pi*3/7),c[1]-265*math.cos(k*2*math.pi*3/7)) for k in range(8)];d.line(P,fill=225,width=5)
        dr.ellipse([c[0]-70,c[1]-70,c[0]+70,c[1]+70],fill=255);dr.ellipse([c[0]-35,c[1]-85,c[0]+90,c[1]+45],fill=0)
    for L,col in((ink,(38,24,16)),(red,(125,26,16))):
        m=np.asarray(L.filter(ImageFilter.GaussianBlur(1.3)))/255.*np.clip(.9+ns(10,.5),0,1);base=base*(1-m[...,None])+np.array(col)*m[...,None]
    Image.fromarray(np.clip(base,0,255).astype('uint8')).save(name)
page('L.png',T1,1,'L',False);page('R.png',T2,2,'A',True)
