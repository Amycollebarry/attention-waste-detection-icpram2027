# Figure 3 of the paper (qualitative comparison). Run from the repository root, with gt/test_labels.json,
# runs/<run>_test/predictions.json and the four selected test images in fig3img/<name>.PNG.
import sys, json, numpy as np, matplotlib
from pathlib import Path
matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.patches as pa
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'evaluation'))
from eval_lib import load_gt, OUR
gt, sidx, _ = load_gt('gt/test_labels.json')
sel=json.load(open(Path(__file__).resolve().parent / 'fig3_selection.json')); names=sel['gains']+sel['losses']
COL={1:'#E69F00',2:'#0072B2',3:'#D55E00',4:'#009E73'}
LAB={1:'cardboard',2:'soft plastic',3:'rigid plastic',4:'metal'}
def preds(run):
    P={}
    for p in json.load(open(f'runs/{run}_test/predictions.json')):
        if p['score']>=0.25: P.setdefault(str(p['image_id']),[]).append(p)
    return P
PV, PC = preds('v8s_vanilla_s0'), preds('v8s_cot_bb_s0')
S=0.25  # 1920x1080 -> 480x270
plt.rcParams.update({'font.size':7,'font.family':'serif','pdf.fonttype':42})  # TrueType fonts in the PDF (no Type 3)
fig,axs=plt.subplots(len(names),3,figsize=(7.0,1.33*len(names)+0.35))
for r,n in enumerate(names):
    im=Image.open(f'fig3img/{n}.PNG').convert('RGB').resize((480,270))
    i=sidx[n]
    G=[(c,b) for c in range(1,5) for b in gt.get((i,c),[])]
    sets=[('Ground truth',[(c,[b[0],b[1],b[2]-b[0],b[3]-b[1]]) for c,b in G]),
          ('YOLOv8s',[(p['category_id'],p['bbox']) for p in PV.get(n,[])]),
          ('YOLOv8s + CoT (backbone)',[(p['category_id'],p['bbox']) for p in PC.get(n,[])])]
    for c_,(title,boxes) in enumerate(sets):
        ax=axs[r,c_]; ax.imshow(im); ax.set_xticks([]); ax.set_yticks([])
        for c,(x,y,w,h) in boxes:
            lw=1.6 if c==3 else 0.8
            ax.add_patch(pa.Rectangle((x*S,y*S),w*S,h*S,fill=False,ec=COL[c],lw=lw))
        if r==0: ax.set_title(title,fontsize=8)
        if c_==0: ax.set_ylabel(f'({chr(97+r)})',rotation=0,labelpad=10,va='center',fontsize=8)
handles=[pa.Patch(fc='none',ec=COL[c],lw=1.5,label=LAB[c]) for c in range(1,5)]
fig.legend(handles=handles,loc='lower center',ncol=4,frameon=False,fontsize=7,bbox_to_anchor=(0.5,0.0))
plt.subplots_adjust(left=0.04,right=0.995,top=0.95,bottom=0.06,wspace=0.02,hspace=0.04)
fig.savefig('fig3_qualitative.pdf',dpi=300); fig.savefig('fig3_qualitative.png',dpi=150)
print('ok')
