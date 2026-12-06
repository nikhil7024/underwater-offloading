import re,subprocess,glob,os,sys,json
sys.path.insert(0,os.path.expanduser('~/bin'))
L=os.path.expanduser('~/mnt/RESEARCH/LITERATURE/')
exec(open(os.path.expanduser('~/bin/feat.py')).read().split('def pages')[0].split('import sys,re,subprocess,glob,os')[1])
TERMS.update({'underwater':r'underwater|acoustic link|acoustic channel|seabed|AUV|UUV',
 'offload':r'offload',
 'asuna':r'ASUNA'})
def body(f):
    t=subprocess.run(['pdftotext',f,'-'],capture_output=True,text=True).stdout
    m=list(re.finditer(r'\n\s*(R\s?EFERENCES|References|Bibliography)\s*\n',t))
    return t[:m[-1].start()] if m else t
keys=['underwater','offload','auv_compute','propulsion','battery','recharge','handover','measured','asuna','thorp','queue','deadline','stats','optical','cloud']
rows={}
for f in sorted(glob.glob(L+'*.pdf')):
    if 'Autonomous_Underwater_Vehicles' in f: continue
    t=body(f); n=os.path.basename(f)[:34]
    rows[n]={k:len(re.findall(TERMS[k],t,re.I)) for k in keys}
print('paper'.ljust(35)+' '.join(k[:5].rjust(5) for k in keys))
for n,r in rows.items(): print(n.ljust(35)+' '.join(str(r[k]).rjust(5) for k in keys))
json.dump(rows,open(os.path.expanduser('~/tx/grid.json'),'w'))
