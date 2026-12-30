const{chromium}=require('playwright'),fs=require('fs');(async()=>{const b=await chromium.launch();const only=process.argv[2]?process.argv[2].split(',').map(Number):null;
const font=fs.readFileSync(process.env.FONT).toString('base64');
await Promise.all([0,1,2,3].map(async k=>{const p=await b.newPage();p.on('pageerror',e=>console.log('ERR',e.message));await p.goto('file://'+__dirname+'/scene.html');
await p.evaluate(async f=>{let F=new FontFace('Title','url(data:font/ttf;base64,'+f+')');await F.load();document.fonts.add(F)},font);
for(let i=k;i<300;i+=4){if(only&&!only.includes(i))continue;const d=await p.evaluate(t=>{draw(t);return c.toDataURL('image/jpeg',.94)},i/30);fs.writeFileSync(`${__dirname}/f/${String(i).padStart(4,'0')}.jpg`,Buffer.from(d.split(',')[1],'base64'))}}));await b.close()})()
