"""Relative size of the attention branch, ||gamma * A(B(x))|| / ||B(x)||, for every wrapped layer of the trained
models, averaged over the first 50 images of img/ (sorted by name). Run from the repository root; the weights are
read from runs/<run>/weights/best.pt (or weights/<run>.pt). Results, with the learned gammas, go to contrib.json."""
import sys, glob, json, torch, numpy as np
from pathlib import Path
sys.path.insert(0, '.')
import attention_modules as am
from ultralytics.data.augment import LetterBox
import cv2
torch.set_num_threads(8)
imgs = sorted(glob.glob('img/*.PNG'))[:50]
lb = LetterBox((640, 640), auto=False, stride=32)
def prep(p):
    im = lb(image=cv2.imread(p)); im = im[..., ::-1].transpose(2, 0, 1).copy()
    return torch.from_numpy(im).float()[None] / 255
X = [prep(p) for p in imgs]
stats = {}
def hook_factory(name, store):
    def hook(mod, inp, out):
        if isinstance(mod, am.LateralAttnWrap):  # lateral backbone input, refined before the fusion
            y = inp[0][mod.pos]
        else:
            y = mod.block(inp[0])
        a = mod.attn(y)
        num = (mod.gamma * a).flatten(1).norm(dim=1); den = y.flatten(1).norm(dim=1)
        store.setdefault(name, []).append((num / den).item())
    return hook
out = {}
done = json.load(open('contrib.json')) if Path('contrib.json').exists() else {}
W = {Path(w).stem: w for w in glob.glob('weights/*.pt')}   # optional: best.pt files renamed <run>.pt
W.update({Path(w).parents[1].name: w for w in glob.glob('runs/*/weights/best.pt')})
for run, w in sorted(W.items()):
    if run in done: continue
    ck = torch.load(w, map_location='cpu', weights_only=False)
    m = (ck.get('ema') or ck['model']).float().eval()
    store = {}; hs = []
    for i, layer in enumerate(m.model):
        L = layer; depth = 0
        while isinstance(L, am.AttnWrap):
            hs.append(L.register_forward_hook(hook_factory(f'{i}:{type(L.attn).__name__}', store)))
            L = L.block
    with torch.no_grad():
        for x in X: m(x)
    for h in hs: h.remove()
    done[run] = {k: [float(np.mean(v)), float(np.std(v))] for k, v in store.items()}
    done[run]['_gamma'] = am.gammas(m)
    print(run, {k: round(v[0], 4) for k, v in done[run].items() if k != '_gamma'}, flush=True)
    json.dump(done, open('contrib.json', 'w'), indent=1)
