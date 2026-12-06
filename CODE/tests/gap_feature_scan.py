import sys,re,subprocess,glob,os
L=os.path.expanduser('~/mnt/RESEARCH/LITERATURE/')
TERMS={
 'auv_compute':r'(AUV|UUV|underwater vehicle)s?[^.]{0,80}(comput|CPU|edge server|process)',
 'propulsion':r'propuls|drag force|hydrodynamic|thrust|hovering (power|energy)|flight energy|flying energy|moving energy|travel(l)?ing energy|motion energy|kinetic',
 'battery':r'batter(y|ies)|state of charge|residual energy|remaining energy|energy budget|energy queue',
 'recharge':r'recharg|docking|dock|charging station|battery swap|swap',
 'handover':r'handover|hand-over|hand off|handoff|migrat',
 'measured':r'sea trial|sea-trial|field (experiment|trial|test)|measured|testbed|real[- ]world data|trace|dataset|data set|experiment(al)? data|lake',
 'thorp':r'Thorp|Urick|Francois|Fisher|Wenz',
 'queue':r'queue|backlog|Lyapunov',
 'deadline':r'deadline|tolerable (delay|latency)|maximum (tolerable )?(delay|latency)|latency constraint|delay constraint|success rate|completion rate',
 'stats':r'confidence interval|standard deviation|seeds?\b|random seed|independent runs|averaged over|Monte[- ]Carlo|runs\b|error bar|p-value|Wilcoxon',
 'optical':r'optical',
 'cloud':r'\bcloud\b|satellite|LEO',
}
def pages(f):
    t=subprocess.run(['pdftotext',f,'-'],capture_output=True,text=True).stdout
    ps=t.split('\f'); out=[]; stop=False
    for p in ps:
        if stop: out.append(''); continue
        m=re.search(r'\n\s*(R\s?EFERENCES|References|Bibliography)\s*\n',p)
        if m: p=p[:m.start()]; stop=True
        out.append(re.sub(r'\s+',' ',p))
    return out
pre=sys.argv[1]; keys=sys.argv[2].split(',') if len(sys.argv)>2 else list(TERMS)
n=int(sys.argv[3]) if len(sys.argv)>3 else 4
f=glob.glob(L+pre+'*.pdf')[0]; ps=pages(f)
print('##',os.path.basename(f)[:70],'pages',len(ps))
for k in keys:
    hits=[]
    for i,p in enumerate(ps,1):
        for m in re.finditer(TERMS[k],p,re.I):
            hits.append((i,p[max(0,m.start()-110):m.end()+110]))
    print(f'-- {k}: {len(hits)} hits')
    for i,s in hits[:n]: print(f'   p{i}: …{s}…')

# --- grid mode (2 Dec 2026): counts per paper, references excluded ---
# run: python3 gap_feature_scan.py --grid  (writes NOTES/gap_feature_grid.txt)
