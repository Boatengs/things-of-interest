"""Measures per-class count error of both detectors on held-out COCO 2017 validation images.

Reproduces results/coco_count_error.csv. Needs the first validation shard of the
Hugging Face dataset detection-datasets/coco and both ONNX models in the local
Hugging Face cache (see README). Seed 20261224; 400 images, 200 to choose the
RT-DETR score threshold and 200 held out for reporting.
"""
import sys, glob, json, time, os, collections
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np, pandas as pd, cv2, pyarrow.parquet as pq
from things_of_interest.detectors import FastDetector, OpenVocabularyDetector

CACHE = ".cache"
os.makedirs(CACHE, exist_ok=True)
HUB = os.path.expanduser(os.environ.get("HF_HUB_CACHE", "~/.cache/huggingface/hub"))
shard = glob.glob(f'{HUB}/datasets--detection-datasets--coco/snapshots/*/data/val-00000*.parquet')[0]
mdir = lambda r: glob.glob(f'{HUB}/models--onnx-community--{r}/snapshots/*')[0]

fd = FastDetector(model_dir=mdir("rtdetr_v2_r18vd-ONNX"), threads=2, min_score=0.2)
TARGET_IDS = [0, 1, 2, 3, 5, 7, 9, 16]
TARGET = [fd.labels[i] for i in TARGET_IDS]
print("classes:", TARGET)

meta = pq.read_table(shard, columns=["image_id", "objects"]).to_pandas()
has = meta["objects"].apply(lambda o: any(c in TARGET_IDS for c in o["category"]))
cand = meta.index[has].to_numpy()
rng = np.random.default_rng(20261224)
pick = rng.choice(cand, size=400, replace=False)
tune_idx, test_idx = set(pick[:200].tolist()), set(pick[200:].tolist())
print("images in shard:", len(meta), "| with target classes:", len(cand))

tbl = pq.read_table(shard, columns=["image_id", "image", "objects"])
MIN_SIDE = 32
rows, times = [], []
for k, i in enumerate(sorted(pick.tolist())):
    r = tbl.slice(int(i), 1).to_pylist()[0]
    img = cv2.imdecode(np.frombuffer(r["image"]["bytes"], np.uint8), cv2.IMREAD_COLOR)
    t0 = time.perf_counter(); dets = fd(img); times.append(time.perf_counter() - t0)
    o = r["objects"]
    gt = [(fd.labels[c], (b[2]-b[0])*(b[3]-b[1])) for c, b in zip(o["category"], o["bbox"]) if c in TARGET_IDS]
    rows.append({"idx": int(i), "image_id": r["image_id"], "split": "tune" if i in tune_idx else "test",
                 "gt": gt, "det": [(d.label, d.score, (d.box[2]-d.box[0])*(d.box[3]-d.box[1])) for d in dets if d.label in TARGET]})
json.dump(rows, open(f"{CACHE}/rtdetr_coco400.json", "w"))
print(f"RT-DETR: {len(rows)} images, median {np.median(times)*1000:.0f} ms per image")

def counts(items, thr=None, min_area=0):
    c = collections.Counter()
    for it in items:
        lab, *rest = it
        if thr is not None and rest[0] < thr: continue
        if rest[-1] < min_area: continue
        c[lab] += 1
    return c

def table(rows, getpred, min_area, seed=0):
    recs = []
    for r in rows:
        g = counts(r["gt"], None, min_area); p = getpred(r, min_area)
        for lab in TARGET:
            recs.append({"image": r["idx"], "class": lab, "true": g[lab], "pred": p[lab]})
    df = pd.DataFrame(recs); df["err"] = df.pred - df.true
    return df

def summarize(df, seed=0):
    out = []
    for lab, d in list(df.groupby("class")) + [("all classes", df)]:
        tot = d.true.sum()
        rel = d.err.abs().sum() / tot if tot else np.nan
        # bootstrap over images
        imgs = d.image.unique(); g = d.groupby("image")
        ae = g.err.apply(lambda e: e.abs().sum()).reindex(imgs).to_numpy(); tr = g.true.sum().reindex(imgs).to_numpy()
        b = np.random.default_rng(seed).integers(0, len(imgs), (2000, len(imgs)))
        rb = ae[b].sum(1) / np.maximum(tr[b].sum(1), 1)
        out.append({"class": lab, "true objects": int(tot), "counted": int(d.pred.sum()),
                    "bias %": round(100 * d.err.sum() / tot, 1) if tot else np.nan,
                    "abs error % of true": round(100 * rel, 1) if tot else np.nan,
                    "95% CI low": round(100 * np.percentile(rb, 2.5), 1), "95% CI high": round(100 * np.percentile(rb, 97.5), 1),
                    "exact per image %": round(100 * (d[d.true + d.pred > 0].err == 0).mean(), 1)})
    return pd.DataFrame(out)

tune = [r for r in rows if r["split"] == "tune"]; test = [r for r in rows if r["split"] == "test"]
grid = np.round(np.arange(0.25, 0.80, 0.05), 2)
best = {}
for min_area in (0, MIN_SIDE**2):
    errs = {t: table(tune, lambda r, a, t=t: counts(r["det"], t, a), min_area).err.abs().sum() for t in grid}
    best[min_area] = min(errs, key=errs.get)
    print(f"min object area {min_area}: threshold chosen on tune set = {best[min_area]}")

res = {}
for min_area, name in ((0, "all sizes"), (MIN_SIDE**2, "objects >= 32x32 px")):
    df = table(test, lambda r, a, t=best[min_area]: counts(r["det"], t, a), min_area)
    s = summarize(df); s.insert(0, "objects", name); s.insert(0, "detector", "RT-DETR v2"); res[("rt", name)] = s

# Grounding DINO on the first 60 test images, default thresholds, same class prompt.
ov = OpenVocabularyDetector(TARGET, model_dir=mdir("grounding-dino-tiny-ONNX"), threads=2)
gd_rows, gtimes = [], []
for r in test[:60]:
    rr = tbl.slice(r["idx"], 1).to_pylist()[0]
    img = cv2.imdecode(np.frombuffer(rr["image"]["bytes"], np.uint8), cv2.IMREAD_COLOR)
    t0 = time.perf_counter(); d = ov(img); gtimes.append(time.perf_counter() - t0)
    gd_rows.append({**r, "det": [(x.label, x.score, (x.box[2]-x.box[0])*(x.box[3]-x.box[1])) for x in d]})
json.dump(gd_rows, open(f"{CACHE}/gdino_coco60.json", "w"))
print(f"Grounding DINO: {len(gd_rows)} images, median {np.median(gtimes)*1000:.0f} ms per image")
for min_area, name in ((0, "all sizes"), (MIN_SIDE**2, "objects >= 32x32 px")):
    df = table(gd_rows, lambda r, a: counts(r["det"], None, a), min_area)
    s = summarize(df); s.insert(0, "objects", name); s.insert(0, "detector", "Grounding DINO tiny (60 test images)"); res[("gd", name)] = s
    # RT-DETR on the same 60 images, for a fair comparison
    df2 = table(test[:60], lambda r, a, t=best[min_area]: counts(r["det"], t, a), min_area)
    s2 = summarize(df2); s2.insert(0, "objects", name); s2.insert(0, "detector", "RT-DETR v2 (same 60 images)"); res[("rt60", name)] = s2

allres = pd.concat(res.values(), ignore_index=True)
os.makedirs("results", exist_ok=True)
allres.to_csv("results/coco_count_error.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
print(allres[allres["class"] == "all classes"].to_string(index=False))
print(res[("rt", "objects >= 32x32 px")].to_string(index=False))
print(res[("rt", "all sizes")].to_string(index=False))
json.dump({"thresholds": {str(k): float(v) for k, v in best.items()}, "rtdetr_ms_median": float(np.median(times)*1000),
           "gdino_ms_median": float(np.median(gtimes)*1000), "seed": 20261224, "images": 400}, open("results/coco_eval_settings.json", "w"), indent=1)
