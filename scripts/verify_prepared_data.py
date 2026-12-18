import sys, numpy as np, pandas as pd, torch
sys.path.insert(0,'.')
from fef import SEED
from fef.data import MaskStore, CLASSES
from fef.baselines import baseline_map
from fef import metrics as MT
from scripts.run_evaluation import select_instances
prep, ds = sys.argv[1], sys.argv[2]
ids = np.load(f"{prep}/{ds}_test_ids.npy")
masks = MaskStore(prep, ds, "test", 176)
rng = np.random.default_rng(SEED); rng.choice(64, size=8, replace=False)
inst = select_instances(masks, ids, 150, len(CLASSES[ds]), rng)
d = pd.read_csv(f"results/{ds}_resnet18_per_instance.csv")
c = d[d['map']=='Centre bias'].sort_values('instance')
same = [(str(img), cls) == (str(r.image_id), int(r.class_index)) for (_, cls, img), r in zip(inst, c.itertuples())]
print('instance list identical:', all(same), sum(same), len(same))
cen = baseline_map('Centre bias', torch.zeros(3,176,176))
diff=[]
for (_, cls, img), r in zip(inst, c.itertuples()):
    gt = masks.get(img, cls); v,_ = MT.cfs(cen, gt, tau=None); diff.append(abs(v - r.CFS))
print('max |CFS recomputed - stored| for centre prior:', max(diff))
