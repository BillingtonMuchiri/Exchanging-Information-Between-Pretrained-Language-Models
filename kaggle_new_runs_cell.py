# =====================================================================================
# NEW RUNS FOR THE IJCDS REVISION - ONE KAGGLE CELL, SWITCHABLE, RESUMABLE
#   exp7   7B receiver/source: does the headroom regression (fitted on the 56 Exp-4 pairs) predict 16 new pairs?     [GPU, ARC-Easy]
#   exp8   generative task (SciQ without choices, frozen models, no training): does the headroom relation hold?       [GPU]
#   seeds  Exp. 9a: seeds 2,3,4 for the Exp-4/5/6 arms (text hint, KD, ridge bridge, shuffled hint), LOMO per seed    [CPU only]
#   info   Exp. 9b: information budget varied (hint corruption p; PCA-bottleneck bridge k), supervision fixed         [CPU only]
#   budget Exp. 9c: supervision budget varied (n = 100..1200 labelled items), same n for every method                [CPU only]
#   proj   Exp. 3c: re-stabilised trained projector (lower LR, warm-up, cosine, smaller prefix scale), 3 seeds, plus
#          a one-change-at-a-time diagnosis of the collapsed TinyLlama->Pythia-410M runs                              [GPU, multiple choice]
# Pre-specified hypotheses (V1-V3, W1-W3, S1-S3, I1-I2, B1-B2, P1-P4) are in the comments of each section below.
#
# HOW TO USE (edit only the three switches below, then run the cell):
#   RUN = comma-separated list, e.g. "exp8,proj"; shortcuts "both" (exp7+exp8), "cpu" (seeds+info+budget; NOT tasks), "all".
#   TEST_MODE = "smoke" or "full" (only these two).
#               "smoke"  quick check with REAL models/data, minutes, writes to separate *_smoke folders (never mixed with the full run):
#                        exp7 loads the 7B model and extracts 8 items; exp8 runs 3 small models on 40 items; proj runs one pair,
#                        one seed, 64 training items; seeds/info/budget run 3 models (6 pairs), one seed, on the real Exp-4 features.
#               "full"   the complete run. Run "smoke" first, then switch this one word to "full".
#   ANALYSE_ONLY = True  only (re)build reports from the CSV files without computing anything.
# RESUME: add the previous session's output as a Kaggle Input (folders exp7/ exp8/ exp9/ exp3c/ are restored automatically).
#   Every module resumes from its CSV files (pair / seed / arm level); the 7B extraction also resumes inside the long step.
# INPUTS NEEDED: exp7, seeds, info, budget need the Experiment-4 output as an Input (exp4/data_full.json and exp4/features/*.npy:
#   same items, same features). exp8 and proj download their data (Internet ON); proj needs no earlier output.
# SUGGESTED ORDER (each is a separate session; GPU modules need a T4 x2 or a single T4 for the small ones):
#   1. RUN="cpu"  (any machine, ~1-2 h, untested time)       2. RUN="exp8" (40-90 min)       3. RUN="exp7" (1-2 h)
#   4. RUN="proj" (about 92 training runs: probably 6-9 h, i.e. two sessions; stops itself at P3_TIME_H, re-run to resume)
#   (optional) RUN="tasks": needs the arcc/sciq feature files in the Exp-4 output; skipped with a message if they are missing
# OUTPUT: exp7/exp7_results.zip, exp8/exp8_results.zip, exp9/exp9_results.zip, exp3c/exp3c_results.zip - send these back.
# =====================================================================================
RUN          = "cpu"      # any of: "exp7" "exp8" "seeds" "info" "budget" "proj"  - comma-separated, e.g. "exp8,seeds"
                          # shortcuts: "both" = exp7+exp8 ; "cpu" = seeds+info+budget (no GPU needed) ; "all" = everything
TEST_MODE    = "smoke"    # "smoke" (quick check with real models/data, separate *_smoke folders) | "full" (complete run)
ANALYSE_ONLY = False      # True = only (re)build reports from existing CSV files

import os, sys, json, time, glob, shutil, gc, math, re, string, itertools, zipfile, warnings, zlib
import numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy import stats as sps
warnings.filterwarnings("ignore")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
_ALIAS = {"both": "exp7,exp8", "cpu": "seeds,info,budget", "all": "exp7,exp8,seeds,info,budget,tasks,proj"}
WANT = {x.strip() for w in RUN.split(",") for x in _ALIAS.get(w.strip(), w.strip()).split(",") if x.strip()}
assert WANT <= {"exp7", "exp8", "seeds", "info", "budget", "tasks", "proj"} and WANT, f"bad RUN {RUN!r}"
assert TEST_MODE in ("smoke", "full"), f'TEST_MODE must be "smoke" or "full", not {TEST_MODE!r}'
SMOKE = TEST_MODE == "smoke"
SFX = "_smoke" if SMOKE else ""                      # smoke runs write to their own folders, so they never mix with the full run

def derange(rs, n):
    """Random permutation without fixed points (a single n-cycle): in a shuffled-hint control no item keeps its own hint."""
    if n < 2: return np.arange(n)
    p = rs.permutation(n); d = np.empty(n, dtype=int); d[p] = np.roll(p, -1); return d

def first_answer(txt):
    """First non-empty line of a generation; a line that starts a new demo ('Question:' ...) means the model gave no answer."""
    for l in txt.split("\n"):
        l = l.strip()
        if l: return "" if l.lower().startswith(("question:", "a peer model")) else l
    return ""

def restore_from(name, base):
    """Copy files of a previous session (Kaggle Input folder <name>/) that are not yet present."""
    if SMOKE: return                                  # a smoke run starts clean
    n = 0
    for src in glob.glob(f"/kaggle/input/**/{name}", recursive=True):
        for root, _, files in os.walk(src):
            for f in files:
                s = os.path.join(root, f); d = os.path.join(base, os.path.relpath(s, src))
                if not os.path.exists(d): os.makedirs(os.path.dirname(d), exist_ok=True); shutil.copy2(s, d); n += 1
    if n: print(f"[resume] restored {n} files for {name} from a previous session")

def md(df):
    try: return df.to_markdown(index=False)
    except Exception: return "```\n" + df.to_string(index=False) + "\n```"

def ols(X, yv):
    A = np.c_[np.ones(len(X)), X]; return np.linalg.solve(A.T @ A + 1e-6 * np.eye(A.shape[1]), A.T @ yv)
def ols_pred(beta, X): return np.c_[np.ones(len(X)), X] @ beta

# ####################################################################################
# ################################## EXPERIMENT 7 ####################################
# ####################################################################################

# ----------------------------------- CONFIG ------------------------------------------
SEEDS        = [0, 1]
N_POOL       = 1600       # keep identical to Experiment 4
N_TRAIN      = 1200
N_TEST       = 600
MODELS_OLD = {            # the eight Experiment 4 models (identical identifiers)
    "qwen05": "Qwen/Qwen2.5-0.5B", "qwen15": "Qwen/Qwen2.5-1.5B",
    "smol135": "HuggingFaceTB/SmolLM2-135M", "smol360": "HuggingFaceTB/SmolLM2-360M", "smol17": "HuggingFaceTB/SmolLM2-1.7B",
    "tiny11": "TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T", "pythia410": "EleutherAI/pythia-410m", "opt350": "facebook/opt-350m",
}
NEW_KEY      = "big7"
NEW_MODEL    = "Qwen/Qwen2.5-7B"        # ungated. For a different family use e.g. "mistralai/Mistral-7B-v0.1"
LOAD_MODE    = "auto"                    # "auto" = 4-bit if bitsandbytes is importable else fp16 sharded over the GPUs; "4bit"; "fp16"
MODELS       = dict(MODELS_OLD); MODELS[NEW_KEY] = NEW_MODEL
SPLITS       = ["train", "arce"]         # ARC-Easy only (pool for training/validation, test set for the outcome)
TASKS        = ["arce"]
LAYER_FRAC   = 0.75
BATCH        = 48                        # small models
BATCH_BIG    = 16                        # 7B model
MAXLEN       = 160
L2_GRID      = [1e-4, 1e-3, 1e-2, 1e-1]
RIDGE_GRID   = [1e1, 1e2, 1e3, 1e4]
N_BOOT       = 2000
WORTH        = 0.01                      # "worth building" if the text hint gains more than 1 point
BASE = f"/kaggle/working/exp7{SFX}" if os.path.exists("/kaggle") else os.path.abspath(f"./exp7{SFX}")
for d in ["features", "report"]:
    os.makedirs(f"{BASE}/{d}", exist_ok=True)
BASE_FEAT = f"{BASE}/features"

restore_from("exp7", BASE)
# ------------------- locate the Experiment 4 outputs (features + the exact item list) ----------------
def find_exp4():
    cands = [os.path.abspath("./exp4"), "/kaggle/working/exp4"] + sorted(glob.glob("/kaggle/input/**/exp4", recursive=True))
    for c in cands:
        if os.path.exists(f"{c}/data_full.json") and os.path.isdir(f"{c}/features"): return c
    return None
EXP4 = find_exp4()
if EXP4 is None and (WANT & {"exp7", "seeds", "info", "budget", "tasks"}):
    sys.exit("Experiment 4 outputs not found. Add them as an Input: need exp4/data_full.json and exp4/features/*.npy")

def e7_build_data():
    data = json.load(open(f"{EXP4}/data_full.json"))          # identical items to Experiment 4
    assert len(data["train"]) == N_POOL and len(data["arce"]) == N_TEST, "item counts differ from Experiment 4 configuration"
    return data

# ------------------------------ FEATURE EXTRACTION -----------------------------------
def prompts(items, hint):          # identical to Experiment 4
    out = []
    for it in items:
        for h in (range(4) if hint else [None]):
            for c in it["c"]:
                if hint: out.append(f"Question: {it['q']}\nA peer model suggests: {it['c'][h]}\nAnswer: {c}")
                else:    out.append(f"Question: {it['q']}\nAnswer: {c}")
    return out

def feat_path(key, split, hint):
    return f"{BASE_FEAT}/{key}_{split}_{'hint' if hint else 'base'}.npy"

def old_feat_path(key, split, hint):
    return f"{EXP4}/features/{key}_{split}_{'hint' if hint else 'base'}.npy"

def load_big_model():
    import torch
    from transformers import AutoTokenizer, AutoModel
    tok = AutoTokenizer.from_pretrained(NEW_MODEL)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    use4 = LOAD_MODE == "4bit"
    if LOAD_MODE == "auto":
        try: import bitsandbytes; use4 = True
        except Exception: use4 = False
    if use4:
        from transformers import BitsAndBytesConfig
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
        try:
            model = AutoModel.from_pretrained(NEW_MODEL, quantization_config=q, device_map="auto"); print("[big model] loaded in 4-bit NF4 (fp16 compute)")
        except Exception as e:
            print(f"[big model] 4-bit loading failed ({type(e).__name__}: {str(e)[:120]}); falling back to fp16"); use4 = False
    if not use4:
        gib = sum(torch.cuda.get_device_properties(i).total_memory for i in range(torch.cuda.device_count())) / 2**30 if torch.cuda.is_available() else 0.0
        if gib < 20: sys.exit(f"The fp16 7B model needs about 20 GiB of GPU memory in total, this session has {gib:.0f} GiB, and device_map='auto' would silently offload layers to the CPU (hours instead of minutes). Use a T4 x2 session, or run `!pip install bitsandbytes` (4-bit needs about 6 GiB) and set LOAD_MODE = '4bit'.")
        model = AutoModel.from_pretrained(NEW_MODEL, torch_dtype=torch.float16, device_map="auto")
        print("[big model] loaded in fp16, sharded with device_map='auto'")
    model.eval(); return tok, model

def extract_big(data):
    need = [(s, h) for s in SPLITS for h in (False, True) if not os.path.exists(feat_path(NEW_KEY, s, h))]
    if not need: return
    import torch
    tok, model = load_big_model(); dev = next(model.parameters()).device
    layer = int(round(LAYER_FRAC * model.config.num_hidden_layers)); D = model.config.hidden_size
    print(f"[features] {NEW_MODEL}: {model.config.num_hidden_layers} layers, using hidden_states[{layer}], D={D}")
    for s, h in need:
        t0 = time.time(); items = data[s][:8] if SMOKE else data[s]; texts = prompts(items, h); order = np.argsort([len(t) for t in texts])
        feats = np.zeros((len(texts), D), np.float16); start = 0; part = feat_path(NEW_KEY, s, h) + ".part.npy"; partj = part + ".json"
        if not SMOKE and os.path.exists(part) and os.path.exists(partj):           # resume inside a split (long step)
            start = json.load(open(partj))["next"]; feats = np.load(part); print(f"   resuming {s} {'hint' if h else 'base'} at prompt {start}/{len(texts)}")
        with torch.no_grad():
            for i in range(start, len(texts), BATCH_BIG):
                idx = order[i:i + BATCH_BIG]
                enc = tok([texts[j] for j in idx], return_tensors="pt", padding=True, truncation=True, max_length=MAXLEN).to(dev)
                hs = model(**enc, output_hidden_states=True).hidden_states[layer].float()
                mk_ = enc["attention_mask"].unsqueeze(-1).to(hs.device); m = mk_.float()
                pooled = (torch.where(mk_.bool(), hs, torch.zeros_like(hs)).sum(1) / m.sum(1)).clamp(-6e4, 6e4)   # pads cannot create NaN (0*inf)
                feats[idx] = pooled.cpu().numpy().astype(np.float16)
                if (i // BATCH_BIG) % 100 == 0: print(f"   {s} {'hint' if h else 'base'} {i}/{len(texts)} {time.time()-t0:.0f}s", flush=True)
                if not SMOKE and (i // BATCH_BIG) % 300 == 299:
                    np.save(part + ".tmp.npy", feats); os.replace(part + ".tmp.npy", part); json.dump({"next": i + BATCH_BIG}, open(partj + ".tmp", "w")); os.replace(partj + ".tmp", partj)
        n = len(items); arr = feats.reshape(n, 4, 4, D) if h else feats.reshape(n, 4, D)
        if SMOKE:
            print(f"[smoke] {s} {'hint' if h else 'base'} shape {arr.shape}, finite={np.isfinite(arr).all()}, {time.time()-t0:.0f}s, GPU mem {[round(torch.cuda.max_memory_allocated(i)/2**30,1) for i in range(torch.cuda.device_count())]} GiB")
            assert np.isfinite(arr).all(), "non-finite 7B features in smoke test: fp16 overflow, see the notes in the cell header"
            continue                                                  # never save smoke features
        bad = int((~np.isfinite(arr)).sum())
        assert bad == 0, f"{bad} non-finite values in the {NEW_MODEL} features (fp16 overflow). Set LOAD_MODE='4bit' or use another 7B model (NEW_MODEL)."
        np.save(feat_path(NEW_KEY, s, h), arr)
        for p_ in (part, partj):
            if os.path.exists(p_): os.remove(p_)
        print(f"[features] {NEW_KEY} {s} {'hint' if h else 'base'} {arr.shape} {time.time()-t0:.0f}s")
    del model; gc.collect(); torch.cuda.empty_cache()
    if SMOKE: print("[smoke] Experiment 7 extraction check done - set TEST_MODE = \"full\" for the full run"); return

def load_feat(key, split, hint, data):
    p = feat_path(key, split, hint) if key == NEW_KEY else old_feat_path(key, split, hint)
    return np.load(p)

# ---------------------------- numerics (verbatim from Experiment 4) ----------------------
# ---------------------------- numerics: heads, bridges, metrics ----------------------
def softmax(z): z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)

def fit_head(X, y=None, soft=None, l2=1e-2, seed=0, iters=150):
    """Softmax-over-choices linear scorer; X (n,4,D) standardized. y: hard labels or soft: (n,4) targets."""
    n, _, D = X.shape; X = X.astype(np.float32)
    T = np.eye(4, dtype=np.float32)[y] if soft is None else soft.astype(np.float32)
    w0 = (np.random.RandomState(seed).randn(D) * 0.01).astype(np.float64)
    def f(w):
        z = X @ w.astype(np.float32); p = softmax(z.astype(np.float64))
        loss = -(T * np.log(p + 1e-12)).sum(1).mean() + 0.5 * l2 * (w @ w)
        g = np.einsum("ncd,nc->d", X, (p - T).astype(np.float32)) / n + l2 * w
        return loss, g.astype(np.float64)
    return minimize(f, w0, jac=True, method="L-BFGS-B", options={"maxiter": iters}).x.astype(np.float32)

def head_probs(X, w): return softmax((X.astype(np.float32) @ w).astype(np.float64))

def auto_l2(X, y, seed):
    n = len(y); idx = np.random.RandomState(seed).permutation(n); k = int(0.8 * n); tr, va = idx[:k], idx[k:]
    best, bl = 1e9, L2_GRID[1]
    for l2 in L2_GRID:
        w = fit_head(X[tr], y[tr], l2=l2, seed=seed); p = head_probs(X[va], w)
        nll = -np.log(p[np.arange(len(va)), y[va]] + 1e-12).mean()
        if nll < best: best, bl = nll, l2
    return bl

def oof_probs(X, y, l2, seed, k=5):
    n = len(y); folds = np.array_split(np.random.RandomState(seed + 17).permutation(n), k); P = np.zeros((n, 4))
    for f in folds:
        tr = np.setdiff1d(np.arange(n), f); w = fit_head(X[tr], y[tr], l2=l2, seed=seed); P[f] = head_probs(X[f], w)
    return P

def ece(P, y, bins=15):
    conf, pred = P.max(1), P.argmax(1); acc = (pred == y).astype(float); e = 0.0
    edges = np.linspace(0, 1, bins + 1)
    for a, b in zip(edges[:-1], edges[1:]):
        m = (conf > a) & (conf <= b)
        if m.any(): e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return e

def metrics(P, y): 
    return dict(acc=float((P.argmax(1) == y).mean()), ece=float(ece(P, y)), nll=float(-np.log(P[np.arange(len(y)), y] + 1e-12).mean()))

class Std:
    def __init__(self, X): 
        F = X.reshape(-1, X.shape[-1]).astype(np.float32); self.m = F.mean(0); self.s = F.std(0) + 1e-6
    def __call__(self, X): return ((X.astype(np.float32) - self.m) / self.s)

def ridge_fit(Xs, Yt, lam):
    A = Xs.T @ Xs + lam * np.eye(Xs.shape[1], dtype=np.float32); return np.linalg.solve(A, Xs.T @ Yt).astype(np.float32)

def r2(Y, Yh): return float(1 - ((Y - Yh) ** 2).sum() / (((Y - Y.mean(0)) ** 2).sum() + 1e-9))

class Bridge:
    """Maps standardized source features (.., Ds) -> standardized receiver feature space (.., Dr)."""
    def __init__(self, kind, Xs, Yt, seed):
        self.kind = kind; Xf, Yf = Xs.reshape(-1, Xs.shape[-1]), Yt.reshape(-1, Yt.shape[-1]); n = len(Xf)
        t0 = time.perf_counter(); rs = np.random.RandomState(seed)
        if kind == "ridge":
            idx = rs.permutation(n); k = int(0.8 * n); best, bl = -1e9, RIDGE_GRID[1]
            for lam in RIDGE_GRID:
                W = ridge_fit(Xf[idx[:k]], Yf[idx[:k]], lam); sc = r2(Yf[idx[k:]], Xf[idx[k:]] @ W)
                if sc > best: best, bl = sc, lam
            self.W = ridge_fit(Xf, Yf, bl); self.params = self.W.size
        elif kind == "procrustes":
            k = min(Xf.shape[1], Yf.shape[1], 256)
            _, _, Vs = np.linalg.svd(Xf - Xf.mean(0), full_matrices=False); _, _, Vr = np.linalg.svd(Yf - Yf.mean(0), full_matrices=False)
            self.Vs, self.Vr = Vs[:k].T.astype(np.float32), Vr[:k].T.astype(np.float32)
            Xk, Yk = Xf @ self.Vs, Yf @ self.Vr; U, S, Vt = np.linalg.svd(Xk.T @ Yk, full_matrices=False)
            self.R = (U @ Vt).astype(np.float32); self.scale = float(S.sum() / ((Xk ** 2).sum() + 1e-9)); self.params = k * k
        elif kind == "nonlinear":      # random-ReLU-feature ridge on top-256 PCA of the source (closed form)
            k = min(Xf.shape[1], 256); _, _, Vs = np.linalg.svd(Xf - Xf.mean(0), full_matrices=False); self.Vs = Vs[:k].T.astype(np.float32)
            Z = Xf @ self.Vs; self.Z_s = Z.std() + 1e-6; self.Wr = (rs.randn(k, 1024) / np.sqrt(k)).astype(np.float32)
            H = np.maximum(Z / self.Z_s @ self.Wr, 0); idx = rs.permutation(n); kk = int(0.8 * n); best, bl = -1e9, RIDGE_GRID[1]
            for lam in RIDGE_GRID:
                W = ridge_fit(H[idx[:kk]], Yf[idx[:kk]], lam); sc = r2(Yf[idx[kk:]], H[idx[kk:]] @ W)
                if sc > best: best, bl = sc, lam
            self.W = ridge_fit(H, Yf, bl); self.params = self.W.size
        self.fit_s = time.perf_counter() - t0
    def __call__(self, X):
        sh = X.shape; Xf = X.reshape(-1, sh[-1]).astype(np.float32)
        if self.kind == "ridge": Y = Xf @ self.W
        elif self.kind == "procrustes": Y = self.scale * (Xf @ self.Vs @ self.R) @ self.Vr.T
        else: Y = np.maximum((Xf @ self.Vs) / self.Z_s @ self.Wr, 0) @ self.W
        return Y.reshape(*sh[:-1], -1)

def linear_cka(X, Y):
    X = X - X.mean(0); Y = Y - Y.mean(0)
    return float(np.linalg.norm(Y.T @ X) ** 2 / (np.linalg.norm(X.T @ X) * np.linalg.norm(Y.T @ Y) + 1e-12))

# ----------------------------------- PIPELINE (Experiment 7) --------------------------
def run_experiments(data):
    keys = list(MODELS); y = {s: np.array([it["y"] for it in data[s]]) for s in data}
    F  = {k: {s: load_feat(k, s, False, data) for s in SPLITS} for k in keys}
    FH = {k: {s: load_feat(k, s, True, data) for s in SPLITS} for k in keys}
    rp, pp = f"{BASE}/results7.csv", f"{BASE}/predictors7.csv"
    rows = pd.read_csv(rp).to_dict("records") if os.path.exists(rp) else []; prow = pd.read_csv(pp).to_dict("records") if os.path.exists(pp) else []
    done = {(r["src"], r["rcv"], r["seed"]) for r in prow}
    t_start = time.time()
    for seed in SEEDS:
        if all((a, b, seed) in done for a, b in itertools.permutations(keys, 2)):
            print(f"[experiments] seed {seed} already complete (resumed)"); continue
        perm = np.random.RandomState(seed).permutation(len(data["train"])); tr, va = perm[:N_TRAIN], perm[N_TRAIN:]; ytr, yva = y["train"][tr], y["train"][va]
        std = {k: Std(F[k]["train"][tr]) for k in keys}
        Xtr = {k: std[k](F[k]["train"][tr]) for k in keys}; Xva = {k: std[k](F[k]["train"][va]) for k in keys}; Xte = {k: {s: std[k](F[k][s]) for s in TASKS} for k in keys}
        l2s, probe, oof, pva, pte = {}, {}, {}, {}, {}
        for k in keys:
            l2s[k] = auto_l2(Xtr[k], ytr, seed); probe[k] = fit_head(Xtr[k], ytr, l2=l2s[k], seed=seed); oof[k] = oof_probs(Xtr[k], ytr, l2s[k], seed)
            pva[k] = head_probs(Xva[k], probe[k]); pte[k] = {s: head_probs(Xte[k][s], probe[k]) for s in TASKS}
            print(f"[probe] seed {seed} {k}: val acc {(pva[k].argmax(1) == yva).mean():.3f}, test acc {(pte[k]['arce'].argmax(1) == y['arce']).mean():.3f}", flush=True)
        corr = {k: (pva[k].argmax(1) == yva) for k in keys}
        for a, b in itertools.permutations(keys, 2):
            if (a, b, seed) in done: continue
            rs = np.random.RandomState(zlib.crc32(f"{a}|{b}|{seed}".encode()) % 2**31)   # per-pair stream: identical after a resume
            new_pair = NEW_KEY in (a, b)
            cs, cr = corr[a], corr[b]; either_wrong = (~cs) | (~cr)
            prow.append(dict(src=a, rcv=b, seed=seed, new_pair=new_pair, acc_src_val=cs.mean(), acc_rcv_val=cr.mean(), gap=cs.mean() - cr.mean(),
                             headroom=float((cs & ~cr).mean()), overlap=float((~cs & ~cr).sum() / max(either_wrong.sum(), 1)), n_val=len(yva)))
            out = {"source_alone": pte[a], "receiver_alone": pte[b]}
            hy = oof[a].argmax(1)
            for md_, nm_ in (("candidate", "text_hint"), ("as_run", "text_hint_asrun")):       # primary = construction described in the paper; see LAYOUT NOTE
                Htr_raw = hint_rows(FH[b]["train"][tr], hy, md_); sh = Std(Htr_raw); Htr = sh(Htr_raw)
                w = fit_head(Htr, ytr, l2=auto_l2(Htr, ytr, seed), seed=seed); out[nm_] = {}
                for s in TASKS:
                    hh = pte[a][s].argmax(1); out[nm_][s] = head_probs(sh(hint_rows(FH[b][s], hh, md_)), w)
            if new_pair:                                  # full mechanism set + shuffled-hint control only for the new pairs
                out["ensemble"] = {s: (pte[a][s] + pte[b][s]) / 2 for s in TASKS}
                wk = fit_head(Xtr[b], soft=oof[a], l2=l2s[b], seed=seed); out["kd"] = {s: head_probs(Xte[b][s], wk) for s in TASKS}
                br = Bridge("ridge", Xtr[a], Xtr[b], seed); out["bridge_ridge"] = {s: head_probs(br(Xte[a][s]), probe[b]) for s in TASKS}
                hs_tr = hy[derange(rs, len(hy))]                                   # each training item gets another item's hint
                Hs_raw = hint_rows(FH[b]["train"][tr], hs_tr, "candidate"); shs = Std(Hs_raw); Hs = shs(Hs_raw)
                ws = fit_head(Hs, ytr, l2=auto_l2(Hs, ytr, seed), seed=seed); out["text_hint_shuffled"] = {}
                for s in TASKS:
                    hh = pte[a][s].argmax(1)[derange(rs, len(y[s]))]
                    out["text_hint_shuffled"][s] = head_probs(shs(hint_rows(FH[b][s], hh, "candidate")), ws)
            for m, per in out.items():
                for s in TASKS: r = dict(src=a, rcv=b, seed=seed, mech=m, task=s, new_pair=new_pair); r.update(metrics(per[s], y[s])); rows.append(r)
            if len(prow) % 14 == 0:
                pd.DataFrame(rows).to_csv(rp + ".tmp", index=False); os.replace(rp + ".tmp", rp); pd.DataFrame(prow).to_csv(pp + ".tmp", index=False); os.replace(pp + ".tmp", pp)
        pd.DataFrame(rows).to_csv(rp + ".tmp", index=False); os.replace(rp + ".tmp", rp); pd.DataFrame(prow).to_csv(pp + ".tmp", index=False); os.replace(pp + ".tmp", pp)
        print(f"[experiments] seed {seed} done ({time.time()-t_start:.0f}s)", flush=True)

# ----------------------------------- ANALYSIS (Experiment 7) --------------------------
def auc(score, label):
    pos, neg = score[label], score[~label]
    if len(pos) == 0 or len(neg) == 0: return float("nan")
    return float(sps.mannwhitneyu(pos, neg, alternative="greater").statistic / (len(pos) * len(neg)))

def truncation_report(data):
    """Fraction of prompts longer than MAXLEN tokens (they are truncated on the right, which cuts the candidate and the hint), per tokenizer."""
    from transformers import AutoTokenizer
    rows = []
    for key, name in MODELS.items():
        try: tk = AutoTokenizer.from_pretrained(name)
        except Exception as e_: print(f"[truncation] {key}: tokenizer not available ({type(e_).__name__})"); continue
        for sp_ in SPLITS:
            for h in (False, True):
                n_ = np.array([len(x) for x in tk(prompts(data[sp_], h))["input_ids"]]); rows.append(dict(model=key, split=sp_, hint=h, frac_truncated=float((n_ > MAXLEN).mean()), max_tokens=int(n_.max())))
    os.makedirs(f"{BASE}/report", exist_ok=True); T_ = pd.DataFrame(rows); T_.to_csv(f"{BASE}/report/truncation_rates.csv", index=False)
    if len(T_): print(f"[truncation] prompts longer than {MAXLEN} tokens: max fraction {T_.frac_truncated.max():.4f} (see report/truncation_rates.csv)")

def e7_analyse():
    R = pd.read_csv(f"{BASE}/results7.csv"); PR = pd.read_csv(f"{BASE}/predictors7.csv"); rep = f"{BASE}/report"; L = []
    if os.path.exists(f"{rep}/truncation_rates.csv"):
        T_ = pd.read_csv(f"{rep}/truncation_rates.csv"); w_ = T_.loc[T_.frac_truncated.idxmax()]
        L.append(f"Prompt truncation at MAXLEN={MAXLEN} tokens (right side, as in Experiment 4): at most {100*w_.frac_truncated:.2f}% of prompts ({w_.model}, {w_.split}, hint={bool(w_.hint)}); {100*float(T_[T_.model == NEW_KEY].frac_truncated.max()):.2f}% for the 7B tokenizer. Table: truncation_rates.csv\n")
    arce = R[R.task == "arce"].pivot_table(index=["src", "rcv", "seed"], columns="mech", values="acc").reset_index()
    D = arce.merge(PR, on=["src", "rcv", "seed"]).copy(); D["gain_text"] = D.text_hint - D.receiver_alone
    D["gain_asrun"] = (D.text_hint_asrun - D.receiver_alone) if "text_hint_asrun" in D.columns else np.nan
    P = D.groupby(["src", "rcv"], as_index=False).agg(gain_text=("gain_text", "mean"), gap=("gap", "mean"), headroom=("headroom", "mean"), new_pair=("new_pair", "max"))
    P["role"] = np.where(~P.new_pair, "old", np.where(P.src == NEW_KEY, "big7_source", "big7_receiver")); P.to_csv(f"{rep}/E7_pair_table.csv", index=False)
    old, new = P[~P.new_pair].reset_index(drop=True), P[P.new_pair].reset_index(drop=True)
    L.append(f"# Experiment 7 report\n\nModel: {NEW_MODEL} (mode: see run log). Old pairs: {len(old)} (fit); new pairs: {len(new)} (prediction). Seeds averaged within pair.\n")
    L.append(f"Old pairs: mean gain {100*old.gain_text.mean():+.1f} points; new pairs: mean gain {100*new.gain_text.mean():+.1f}; "
             f"7B as receiver: {100*new[new.role=='big7_receiver'].gain_text.mean():+.1f}; 7B as source: {100*new[new.role=='big7_source'].gain_text.mean():+.1f}.\n")
    # reproducibility of the receiver-alone/source-alone accuracies against Experiment 4 (if its results are available)
    if EXP4 and os.path.exists(f"{EXP4}/results4.csv"):
        r4 = pd.read_csv(f"{EXP4}/results4.csv"); r4 = r4[(r4.task == "arce") & (r4.mech == "receiver_alone")].set_index(["src", "rcv", "seed"]).acc
        mine = R[(R.task == "arce") & (R.mech == "receiver_alone") & (~R.new_pair)].set_index(["src", "rcv", "seed"]).acc
        j = pd.concat([r4.rename("e4"), mine.rename("e7")], axis=1).dropna(); L.append(f"Reproduction check vs Experiment 4 (receiver alone, {len(j)} cells): max abs difference {float((j.e4 - j.e7).abs().max()):.4f}\n")
        r4t = pd.read_csv(f"{EXP4}/results4.csv"); r4t = r4t[(r4t.task == "arce") & (r4t.mech.isin(["text_hint", "receiver_alone"]))].pivot_table(index=["src", "rcv", "seed"], columns="mech", values="acc")
        g4 = (r4t.text_hint - r4t.receiver_alone).rename("g4"); g7 = D[~D.new_pair].set_index(["src", "rcv", "seed"]).gain_asrun.rename("g7")
        jj = pd.concat([g4, g7], axis=1).dropna(); L.append(f"Reproduction check vs Experiment 4 (the legacy as-run construction, {len(jj)} cells): max abs difference {float((jj.g4 - jj.g7).abs().max()):.4f}\n")
    if "text_hint_asrun" in D.columns:
        Pc = D.groupby(["src", "rcv"], as_index=False).agg(g_new=("gain_text", "mean"), h=("headroom", "mean"), g_old=("gain_asrun", "mean"))
        L.append(f"Construction check (see LAYOUT NOTE): mean gain, described construction (used for all analyses here) {Pc.g_new.mean():+.4f}; legacy as-run construction {Pc.g_old.mean():+.4f}; Spearman(headroom, gain) {sps.spearmanr(Pc.h, Pc.g_new)[0]:.3f} vs {sps.spearmanr(Pc.h, Pc.g_old)[0]:.3f}; correlation between the two gains {np.corrcoef(Pc.g_new, Pc.g_old)[0,1]:.3f}.\n")
    sets = {"mean only": [], "gap": ["gap"], "headroom": ["headroom"], "gap+headroom": ["gap", "headroom"]}
    yo, yn = old.gain_text.values, new.gain_text.values; rows = []; pred_new = {}
    for nm, cols in sets.items():
        if cols: beta = ols(old[cols].values, yo); pred = ols_pred(beta, new[cols].values)
        else: pred = np.full(len(new), yo.mean())
        pred_new[nm] = pred; sse = ((yn - pred) ** 2).sum()
        rows.append(dict(predictors=nm, R2_vs_new_mean=1 - sse / ((yn - yn.mean()) ** 2).sum(), R2_vs_train_mean=1 - sse / ((yn - yo.mean()) ** 2).sum(), RMSE=float(np.sqrt(((yn - pred) ** 2).mean())),
                         MAE=float(np.abs(yn - pred).mean()), spearman=float(sps.spearmanr(pred, yn)[0]) if cols else float("nan"), AUC_gain_gt_1pt=auc(pred, yn > WORTH) if cols else 0.5))
    T = pd.DataFrame(rows); T.to_csv(f"{rep}/E7_prediction.csv", index=False); L.append("## V1: prediction of the new pairs from a regression fitted on the 56 old pairs\n\n" + md(T.round(3)) + "\n")
    L.append(f"New pairs with gain above one point: {(yn > WORTH).sum()} of {len(yn)}; headroom: Spearman with gain {sps.spearmanr(new.headroom, yn)[0]:.3f}, gap: {sps.spearmanr(new.gap, yn)[0]:.3f}.\n")
    # cluster bootstrap over the 8 small partner models (each contributes one pair as source and one as receiver)
    partner = np.where(new.src == NEW_KEY, new.rcv, new.src); partners = sorted(set(partner)); rb = np.random.RandomState(1); bs = {k: [] for k in ["headroom", "gap+headroom"]}
    for _ in range(N_BOOT):
        pick = rb.choice(partners, len(partners), replace=True); idx = np.concatenate([np.where(partner == p)[0] for p in pick])
        for nm in bs:
            sse = ((yn[idx] - pred_new[nm][idx]) ** 2).sum(); sst = ((yn[idx] - yn[idx].mean()) ** 2).sum()
            if sst > 0: bs[nm].append(1 - sse / sst)
    for nm, v in bs.items():
        ci = f"[{np.percentile(v,2.5):.2f}, {np.percentile(v,97.5):.2f}]" if len(v) > 20 else "not defined (new-pair gains are constant in the resamples)"
        L.append(f"R2 (vs new-pair mean), {nm}: 95% cluster-bootstrap interval over the 8 partner models {ci} (the {len(new)} pairs share one model; interpret with care).\n")
    # V2: shuffled-hint control
    S = R[(R.task == "arce") & R.new_pair].pivot_table(index=["src", "rcv", "seed"], columns="mech", values="acc").reset_index()
    S = S.groupby(["src", "rcv"], as_index=False).mean(numeric_only=True); S["true_minus_recv"] = S.text_hint - S.receiver_alone; S["true_minus_shuf"] = S.text_hint - S.text_hint_shuffled
    S["role"] = np.where(S.src == NEW_KEY, "big7_source", "big7_receiver"); S.to_csv(f"{rep}/E7_shuffled_control.csv", index=False)
    pt = np.where(S.src == NEW_KEY, S.rcv, S.src); pts = sorted(set(pt)); L.append("## V2/V3: shuffled-hint control and role of the 7B model (points, 95% cluster-bootstrap over partner models)\n")
    for lab, mask in [("all 16 new pairs", np.ones(len(S), bool)), ("7B as receiver", (S.role == "big7_receiver").values), ("7B as source", (S.role == "big7_source").values)]:
        for col, nm in [("true_minus_recv", "true hint - receiver alone"), ("true_minus_shuf", "true hint - shuffled hint")]:
            v = S[col].values[mask]; p_ = pt[mask]; bb = []
            for _ in range(N_BOOT):
                pk = rb.choice(sorted(set(p_)), len(set(p_)), replace=True); bb.append(np.mean(np.concatenate([v[p_ == q] for q in pk])))
            L.append(f"- {lab}: {nm}: {100*v.mean():+.1f} [{100*np.percentile(bb,2.5):+.1f}, {100*np.percentile(bb,97.5):+.1f}]; positive in {(v > 0).sum()} of {len(v)} pairs")
    L.append("")
    # figure: old pairs grey, 7B pairs coloured, fit from the old pairs
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(3.45, 2.7), dpi=300); beta = ols(old[["headroom"]].values, yo); xs = np.linspace(0, max(P.headroom.max(), 0.5), 50)
    ax.plot(xs, ols_pred(beta, xs[:, None]), color="grey", lw=1); ax.scatter(old.headroom, old.gain_text, s=9, color="#b0b0b0", label="56 original pairs")
    for role, c, lab in [("big7_receiver", "#d98324", "7B as receiver"), ("big7_source", "#2a6f97", "7B as source")]:
        q = new[new.role == role]; ax.scatter(q.headroom, q.gain_text, s=16, color=c, label=lab, zorder=3)
    ax.axhline(0, color="black", lw=0.6); ax.set_xlabel("Validation headroom $H(S,R)$"); ax.set_ylabel("Text-hint gain over receiver"); ax.legend(fontsize=6.5, frameon=False)
    for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
    fig.tight_layout(); fig.savefig(f"{rep}/fig_scale.pdf")
    open(f"{rep}/E7_report.md", "w").write("\n".join(L)); print("\n".join(L))
    with zipfile.ZipFile(f"{BASE}/exp7_results.zip", "w") as z:
        for f in ["results7.csv", "predictors7.csv"]: z.write(f"{BASE}/{f}", f)
        for f in glob.glob(f"{rep}/*"): z.write(f, "report/" + os.path.basename(f))
    print(f"\nWrote {BASE}/exp7_results.zip - send this file back.")


# ####################################################################################
# ################################## EXPERIMENT 8 ####################################
# ####################################################################################
QUICK_TEST = SMOKE   # smoke mode = quick test for Experiment 8
E8_N_VAL, E8_N_TEST, MAX_NEW, GEN_BATCH, E8_N_BOOT = 400, 300, 10, 32, 2000
SMALL = dict(MODELS_OLD)
if QUICK_TEST:
    SMALL = {k: SMALL[k] for k in ["smol135", "smol360", "qwen05"]}; E8_N_VAL, E8_N_TEST, E8_N_BOOT = 40, 40, 200
BASE8 = f"/kaggle/working/exp8{SFX}" if os.path.exists("/kaggle") else os.path.abspath(f"./exp8{SFX}")
os.makedirs(f"{BASE8}/report", exist_ok=True)
GENP = f"{BASE8}/generations.csv"

restore_from("exp8", BASE8)

# ----------------------------------- DATA --------------------------------------------
def e8_build_data():
    path = f"{BASE8}/data_{'quick' if QUICK_TEST else 'full'}.json"
    if os.path.exists(path): return json.load(open(path))
    rng = np.random.RandomState(0)
    from datasets import load_dataset
    def load(split):
        try: ds = load_dataset("allenai/sciq", split=split)
        except Exception: ds = load_dataset("sciq", split=split)
        return [dict(q=r["question"].strip(), a=r["correct_answer"].strip(), d=r["distractor1"].strip()) for r in ds]
    tr, te = load("train"), load("test")
    data = {"demo": tr[:4], "val": tr[4:4 + E8_N_VAL], "test": [te[i] for i in rng.permutation(len(te))[:E8_N_TEST]]}
    json.dump(data, open(path, "w")); return data

# ----------------------------------- PROMPTS & SCORING --------------------------------
def demo_block(demos, hint):
    out = ""
    for i, d in enumerate(demos):
        if hint: out += f"Question: {d['q']}\nA peer model suggests: {d['a'] if i < 2 else d['d']}\nAnswer: {d['a']}\n\n"
        else:    out += f"Question: {d['q']}\nAnswer: {d['a']}\n\n"
    return out

def make_prompt(demos, q, hint_text=None):
    if hint_text is None: return demo_block(demos, False) + f"Question: {q}\nAnswer:"
    return demo_block(demos, True) + f"Question: {q}\nA peer model suggests: {hint_text}\nAnswer:"

def norm(t):
    t = t.lower().strip(); t = re.sub(r"\b(a|an|the)\b", " ", t); t = t.translate(str.maketrans("", "", string.punctuation)); return " ".join(t.split())
def score(gen, gold): g, a = norm(gen), norm(gold); return dict(contain=int(len(a) > 0 and re.search(r"(?<!\w)" + re.escape(a) + r"(?!\w)", g) is not None), em=int(a == g))   # whole-word containment

# ----------------------------------- GENERATION ---------------------------------------
class Gen:
    def __init__(self, key):
        self.key = key
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        self.torch = torch; self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(SMALL[key]); self.tok.padding_side = "left"; self.tok.truncation_side = "left"
        if self.tok.pad_token is None: self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(SMALL[key], torch_dtype=torch.float16 if self.dev == "cuda" else torch.float32).to(self.dev).eval()
    def __call__(self, prompts):
        out = [None] * len(prompts); order = np.argsort([len(p) for p in prompts])
        with self.torch.no_grad():
            for i in range(0, len(prompts), GEN_BATCH):
                idx = order[i:i + GEN_BATCH]
                enc = self.tok([prompts[j] for j in idx], return_tensors="pt", padding=True, truncation=True, max_length=900).to(self.dev)
                g = self.model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False, pad_token_id=self.tok.pad_token_id)
                for j, seq in zip(idx, g[:, enc["input_ids"].shape[1]:]):
                    out[j] = first_answer(self.tok.decode(seq, skip_special_tokens=True))
        return out
    def close(self):
        del self.model; gc.collect(); self.torch.cuda.empty_cache()

def load_gens():
    """Resume from generations.csv (columns: key, i, text)."""
    if not os.path.exists(GENP): return {}
    d = pd.read_csv(GENP, keep_default_na=False, dtype=str); G = {}
    for k, g in d.groupby("key", sort=False): G[k] = g.sort_values("i", key=lambda s: s.astype(int)).text.tolist()
    return G
def save_gens(G):
    rows = [(k, i, t) for k, v in G.items() for i, t in enumerate(v)]
    pd.DataFrame(rows, columns=["key", "i", "text"]).to_csv(GENP + ".tmp", index=False); os.replace(GENP + ".tmp", GENP)

def run_generation(data):
    G = load_gens(); keys = list(SMALL); demos = data["demo"]; t0 = time.time()
    items = {"val": data["val"], "test": data["test"]}
    # 1) no-hint generations of every model on val + test (these are the receiver-alone answers AND the source answers)
    for k in keys:
        if all(f"{k}|{s}|nohint" in G for s in items): continue
        g = Gen(k)
        for s in items: G[f"{k}|{s}|nohint"] = g([make_prompt(demos, it["q"]) for it in items[s]])
        bad_ = np.mean([bool(re.fullmatch(r"[!\s]*", t)) for s in items for t in G[f"{k}|{s}|nohint"]])
        if bad_ > 0.2: print(f"[gen] WARNING: {100*bad_:.0f}% of {k} generations are empty or '!!!' (fp16 NaN?). Results for this model are unreliable; load it in float32.")
        g.close(); save_gens(G); print(f"[gen] {k} no-hint done ({time.time()-t0:.0f}s)", flush=True)
    # 2) hint and shuffled-hint generations for every ordered pair (load each receiver once)
    rs = np.random.RandomState(0); shuf = {s: derange(rs, len(items[s])) for s in items}
    for r in keys:
        todo = [(s_, r) for s_ in keys if s_ != r and not all(f"{s_}>{r}|{s}|{c}" in G for s in items for c in ("hint", "shuf"))]
        if not todo: continue
        g = Gen(r)
        for s_, r_ in todo:
            for s in items:
                src = G[f"{s_}|{s}|nohint"]; hs = [h if h else "unknown" for h in src]
                G[f"{s_}>{r_}|{s}|hint"] = g([make_prompt(demos, it["q"], hs[i]) for i, it in enumerate(items[s])])
                if s == "test": G[f"{s_}>{r_}|{s}|shuf"] = g([make_prompt(demos, it["q"], hs[shuf[s][i]]) for i, it in enumerate(items[s])])
                else:           G[f"{s_}>{r_}|{s}|shuf"] = [""]   # placeholder (shuffled control only on test)
        g.close(); save_gens(G); print(f"[gen] receiver {r}: {len(todo)} sources done ({time.time()-t0:.0f}s)", flush=True)
    return G

# ----------------------------------- ANALYSIS ------------------------------------------
def acc(gens, items, field="contain"): return np.array([score(g, it["a"])[field] for g, it in zip(gens, items)], float)
def e8_analyse(data, G):
    keys = list(SMALL); V, T = data["val"], data["test"]; rows = []
    need_ = [f"{k}|{s}|nohint" for k in keys for s in ("val", "test")] + [f"{a_}>{b_}|test|{c_}" for a_, b_ in itertools.permutations(keys, 2) for c_ in ("hint", "shuf")]
    miss_ = [k_ for k_ in need_ if k_ not in G]
    if miss_: print(f"[exp8] {len(miss_)} generation sets are missing (first: {miss_[0]}). Add the previous session's exp8 folder as an Input, or run without ANALYSE_ONLY to generate them."); return
    for s_, r_ in itertools.permutations(keys, 2):
        cs, cr = acc(G[f"{s_}|val|nohint"], V), acc(G[f"{r_}|val|nohint"], V)
        a_r, a_h, a_s = acc(G[f"{r_}|test|nohint"], T), acc(G[f"{s_}>{r_}|test|hint"], T), acc(G[f"{s_}>{r_}|test|shuf"], T)
        rows.append(dict(src=s_, rcv=r_, acc_src_val=cs.mean(), acc_rcv_val=cr.mean(), gap=cs.mean() - cr.mean(), headroom=float(((cs == 1) & (cr == 0)).mean()),
                         acc_recv=a_r.mean(), acc_hint=a_h.mean(), acc_shuf=a_s.mean(), gain=a_h.mean() - a_r.mean(), hint_minus_shuf=a_h.mean() - a_s.mean(),
                         src_test_acc=acc(G[f"{s_}|test|nohint"], T).mean()))
    P = pd.DataFrame(rows); P.to_csv(f"{BASE8}/report/E8_pair_table.csv", index=False); L = ["# Experiment 8 report (generative SciQ; frozen models; no training)\n"]
    L.append(f"Receiver-alone test accuracy (normalized containment): " + ", ".join(f"{k} {acc(G[f'{k}|test|nohint'], T).mean():.3f}" for k in keys) + "\n")
    L.append(f"Mean gain of the hint over receiver alone: {100*P.gain.mean():+.1f} points (range {100*P.gain.min():+.1f} to {100*P.gain.max():+.1f}); pairs with gain above one point: {(P.gain > .01).sum()} of {len(P)}.\n")
    rho_h, rho_g = sps.spearmanr(P.headroom, P.gain)[0], sps.spearmanr(P.gap, P.gain)[0]
    L.append(f"**W1** Spearman(headroom, gain) = {rho_h:.3f}; Spearman(gap, gain) = {rho_g:.3f} (56 pairs; pairs share models).\n")
    # LOMO regression exactly as in Experiment 4: pair (a,b) is predicted from pairs involving neither a nor b
    sets = {"mean only": [], "gap": ["gap"], "headroom": ["headroom"], "gap+headroom": ["gap", "headroom"]}; res = []; yv = P.gain.values
    for nm, cols in sets.items():
        pred = np.zeros(len(P))
        for i, r in P.iterrows():
            m = ~P.src.isin([r.src, r.rcv]) & ~P.rcv.isin([r.src, r.rcv])
            pred[i] = ols_pred(ols(P.loc[m, cols].values, yv[m]), P.loc[[i], cols].values)[0] if cols else yv[m].mean()
        sse = ((yv - pred) ** 2).sum(); res.append(dict(predictors=nm, LOMO_R2=1 - sse / ((yv - yv.mean()) ** 2).sum(), RMSE=float(np.sqrt(((yv - pred) ** 2).mean())),
                                                         spearman=float(sps.spearmanr(pred, yv)[0]) if cols else float("nan")))
    R = pd.DataFrame(res); R.to_csv(f"{BASE8}/report/E8_lomo.csv", index=False); L.append("**W3** leave-two-models-out prediction of the gain:\n\n" + md(R.round(3)) + "\n")
    # W2: hint vs shuffled hint, cluster bootstrap over the 28 unordered pairs
    P["u"] = [tuple(sorted((a, b))) for a, b in zip(P.src, P.rcv)]; us = sorted(set(P.u)); rb = np.random.RandomState(1); g = {u: P[P.u == u] for u in us}
    def boot(col):
        v = [np.mean(np.concatenate([g[us[j]][col].values for j in rb.randint(0, len(us), len(us))])) for _ in range(E8_N_BOOT)]
        return np.percentile(v, 2.5), np.percentile(v, 97.5)
    for col, nm in [("hint_minus_shuf", "hint - shuffled hint"), ("gain", "hint - receiver alone")]:
        lo, hi = boot(col); L.append(f"**W2** {nm}: {100*P[col].mean():+.1f} points, 95% cluster-bootstrap interval over 28 unordered pairs [{100*lo:+.1f}, {100*hi:+.1f}]; positive in {(P[col] > 0).sum()} of 56 pairs.\n")
    hi_ = P.headroom >= P.headroom.quantile(2 / 3); lo_ = P.headroom <= P.headroom.quantile(1 / 3)
    L.append(f"Headroom terciles: lowest third gain {100*P[lo_].gain.mean():+.1f}, hint-shuffled {100*P[lo_].hint_minus_shuf.mean():+.1f}; highest third gain {100*P[hi_].gain.mean():+.1f}, hint-shuffled {100*P[hi_].hint_minus_shuf.mean():+.1f} (points).\n")
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(3.45, 2.6), dpi=300); ax.scatter(P.headroom, P.gain, s=10, color="#2a6f97"); b = np.polyfit(P.headroom, P.gain, 1); xs = np.linspace(P.headroom.min(), P.headroom.max(), 50)
    ax.plot(xs, np.polyval(b, xs), color="#2a6f97", lw=1); ax.axhline(0, color="black", lw=0.6); ax.text(0.04, 0.92, f"Spearman $\\rho$ = {rho_h:.2f}", transform=ax.transAxes)
    ax.set_xlabel("Validation headroom $H(S,R)$"); ax.set_ylabel("Hint gain over receiver alone (generative)")
    for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
    fig.tight_layout(); fig.savefig(f"{BASE8}/report/fig_generative.pdf")
    open(f"{BASE8}/report/E8_report.md", "w").write("\n".join(L)); print("\n".join(L))
    with zipfile.ZipFile(f"{BASE8}/exp8_results.zip", "w") as z:
        z.write(GENP, "generations.csv"); z.write(f"{BASE8}/data_{'quick' if QUICK_TEST else 'full'}.json", "data.json")
        for f in glob.glob(f"{BASE8}/report/*"): z.write(f, "report/" + os.path.basename(f))
    print(f"\nWrote {BASE8}/exp8_results.zip - send this file back.")




# ####################################################################################
# ####### EXPERIMENT 9 (CPU, from the Experiment-4 feature files): more seeds, information sweep, supervision sweep
# ####################################################################################
# Three studies on the 56 ordered pairs of the eight small models, ARC-Easy outcome, same items/features/probes as Exp. 4.
#   "seeds"  : seeds 0-4 (0,1 = the paper's seeds, recomputed) for source_alone, receiver_alone, text_hint, KD, ridge bridge, shuffled-hint control (Exp. 4/5/6 arms).
#              Pre-specified: S1 the pooled text-hint gain is within the seed-to-seed spread of the original two seeds;
#              S2 Spearman(headroom, gain) > 0.8 in every seed; S3 leave-two-models-out R^2 of the headroom model > 0.8 in every seed.
#   "info"   : INFORMATION budget varied with the supervision budget fixed. (a) hint corruption p in {0,.25,.5,.75,1}: the hint
#              is replaced by a random option with probability p at training and test time; (b) a PCA bottleneck of k dimensions
#              in the ridge bridge. Pre-specified: I1 the text-hint gain falls monotonically with p and is ~0 (or negative) at
#              p=1; I2 the bottleneck bridge improves with k but stays below the receiver alone in the gold regime.
#   "tasks"  : INDEPENDENT TEST SETS. The headroom regression fitted on ARC-Easy gains predicts the text-hint gain on ARC-Challenge
#              and SciQ (multiple choice), same 56 pairs, same probes. Pre-specified: T1 out-of-task Spearman > 0.6; T2 R^2 > 0.
#   "budget" : SUPERVISION budget varied (n labelled items 100..1200), same n for receiver-alone, text hint, KD and ridge bridge.
#              Pre-specified: B1 the ordering text hint > KD > bridge (gold regime) holds at every n where the text hint gains;
#              B2 the headroom-gain correlation is positive at every n.
E9_SEEDS   = [0, 1, 2, 3, 4]    # "seeds" study: 0 and 1 are the paper's two seeds, recomputed with the described text-hint construction; 2-4 are new
E9_SEEDS_B = [0, 1]             # "info" and "budget" studies
E9_PS      = [0.0, 0.25, 0.5, 0.75, 1.0]
E9_KS      = [1, 2, 4, 8, 16, 64]
E9_NS      = [100, 200, 400, 800, 1200]
E9_TASKS_EXTRA = ["arcc", "sciq"]   # "tasks" study: independent test sets (ARC-Challenge, SciQ multiple choice) from the Experiment-4 feature files
STUDY9_TASKS = "tasks" in WANT
BASE9 = f"/kaggle/working/exp9{SFX}" if os.path.exists("/kaggle") else os.path.abspath(f"./exp9{SFX}")
os.makedirs(f"{BASE9}/report", exist_ok=True)
restore_from("exp9", BASE9)
KEYS9 = list(MODELS_OLD)
if SMOKE:                                            # smoke: 3 models (6 pairs), first seed of each study, same code path as the full run
    KEYS9 = ["smol135", "smol360", "qwen05"]; E9_SEEDS, E9_SEEDS_B = E9_SEEDS[:1], E9_SEEDS_B[:1]

def e9_ctx(data, seed, extra=False):
    """Everything that is shared by all pairs of one seed (identical recipe to Experiment 4 / 7)."""
    y = {s: np.array([it["y"] for it in data[s]]) for s in data}
    sp9 = ["train", "arce"] + (E9_TASKS_EXTRA if extra else [])
    F  = {k: {s: load_feat(k, s, False, data) for s in sp9} for k in KEYS9}
    FH = {k: {s: load_feat(k, s, True, data) for s in sp9} for k in KEYS9}
    perm = np.random.RandomState(seed).permutation(len(data["train"])); tr, va = perm[:N_TRAIN], perm[N_TRAIN:]
    std = {k: Std(F[k]["train"][tr]) for k in KEYS9}
    c = dict(y=y, FH=FH, F=F, std=std, tr=tr, va=va, ytr=y["train"][tr], yva=y["train"][va], seed=seed)
    c["Xtr"] = {k: std[k](F[k]["train"][tr]) for k in KEYS9}; c["Xva"] = {k: std[k](F[k]["train"][va]) for k in KEYS9}
    c["Xte"] = {k: std[k](F[k]["arce"]) for k in KEYS9}
    c["l2"], c["probe"], c["oof"], c["pva"], c["pte"] = {}, {}, {}, {}, {}
    for k in KEYS9:
        c["l2"][k] = auto_l2(c["Xtr"][k], c["ytr"], seed); c["probe"][k] = fit_head(c["Xtr"][k], c["ytr"], l2=c["l2"][k], seed=seed)
        c["oof"][k] = oof_probs(c["Xtr"][k], c["ytr"], c["l2"][k], seed)
        c["pva"][k] = head_probs(c["Xva"][k], c["probe"][k]); c["pte"][k] = head_probs(c["Xte"][k], c["probe"][k])
    c["corr"] = {k: (c["pva"][k].argmax(1) == c["yva"]) for k in KEYS9}
    return c

def e9_pairinfo(c, a, b):
    cs, cr = c["corr"][a], c["corr"][b]
    return dict(acc_src_val=float(cs.mean()), acc_rcv_val=float(cr.mean()), gap=float(cs.mean() - cr.mean()), headroom=float((cs & ~cr).mean()))

# LAYOUT NOTE. The hint feature files have layout [item, hint, candidate, D] (prompts(): hint outer loop, candidate inner loop).
# The scripts of Experiments 4/5 read them with F[arange(n), :, h, :], which (numpy mixed advanced/slice indexing) returns
# [item, j, D] = prompt with HINT j and the candidate fixed at h, i.e. the hint varies across the four rows. The method as DESCRIBED
# in the paper (fixed hint = the source's answer, receiver scores each CANDIDATE) is F[arange(n), h]. THIS CELL USES THE DESCRIBED
# CONSTRUCTION for every text-hint arm ("text_hint", "text_hint_shuffled", info and budget studies). The legacy construction is kept
# as "text_hint_asrun" so the effect of the correction can be measured and Experiments 4/5 can be reproduced.
def hint_rows(FHs, h, mode):
    n = len(h)
    return FHs[np.arange(n), :, h, :] if mode == "as_run" else FHs[np.arange(n), h]
E9_HINT_MODE = "candidate"      # described construction (used by the info and budget studies; the seeds study also reports the legacy one)

def e9_hint_head(c, a, b, n, hy_train, seed, mode=None):
    """Receiver head trained on hint-augmented features; returns (Std, weights)."""
    mode = mode or E9_HINT_MODE; tr = c["tr"][:n]; H = hint_rows(c["FH"][b]["train"][tr], hy_train[:n], mode); sh = Std(H); Hs = sh(H)
    return sh, fit_head(Hs, c["ytr"][:n], l2=auto_l2(Hs, c["ytr"][:n], seed), seed=seed)

def e9_hint_test(c, b, sh, w, hint_idx, mode=None):
    return head_probs(sh(hint_rows(c["FH"][b]["arce"], hint_idx, mode or E9_HINT_MODE)), w)

def e9_unit_seeds(c, a, b, seed):
    y, rs = c["y"]["arce"], np.random.RandomState(zlib.crc32(f"{a}|{b}|{seed}|seeds".encode()) % 2**31)
    out = {"source_alone": c["pte"][a], "receiver_alone": c["pte"][b]}
    hy = c["oof"][a].argmax(1); n = len(hy); hte = c["pte"][a].argmax(1)
    for md_, nm_ in (("candidate", "text_hint"), ("as_run", "text_hint_asrun")):
        sh, w = e9_hint_head(c, a, b, n, hy, seed, md_); out[nm_] = e9_hint_test(c, b, sh, w, hte, md_)
    wk = fit_head(c["Xtr"][b], soft=c["oof"][a], l2=c["l2"][b], seed=seed); out["kd"] = head_probs(c["Xte"][b], wk)             # Exp. 4 definition: source soft targets only
    wk = fit_head(c["Xtr"][b], soft=0.5 * np.eye(4)[c["ytr"]] + 0.5 * c["oof"][a], l2=c["l2"][b], seed=seed); out["kd_gold"] = head_probs(c["Xte"][b], wk)   # Exp. 5 gold regime
    br = Bridge("ridge", c["Xtr"][a], c["Xtr"][b], seed); out["bridge_ridge"] = head_probs(br(c["Xte"][a]), c["probe"][b])
    hs_tr, hs_te = hy[derange(rs, n)], hte[derange(rs, len(hte))]
    for md_, nm_ in (("candidate", "text_hint_shuffled"), ("as_run", "text_hint_asrun_shuffled")):
        shs, ws = e9_hint_head(c, a, b, n, hs_tr, seed, md_); out[nm_] = e9_hint_test(c, b, shs, ws, hs_te, md_)
    return [dict(src=a, rcv=b, seed=seed, study="seeds", param="", mech=m, **metrics(P, y)) for m, P in out.items()]

_PCA9 = {}      # (source, seed) -> top principal directions; the SVD depends only on the source and the seed, not on the receiver

def e9_unit_info(c, a, b, seed):
    y, rs = c["y"]["arce"], np.random.RandomState(zlib.crc32(f"{a}|{b}|{seed}|info".encode()) % 2**31)
    rows = []; hy = c["oof"][a].argmax(1); hte = c["pte"][a].argmax(1); n = len(hy)
    for p in E9_PS:
        hy_c = np.where(rs.rand(n) < p, rs.randint(4, size=n), hy); hte_c = np.where(rs.rand(len(hte)) < p, rs.randint(4, size=len(hte)), hte)
        sh, w = e9_hint_head(c, a, b, n, hy_c, seed); rows.append(dict(study="info", param=f"p={p}", mech="text_hint_corrupt", **metrics(e9_hint_test(c, b, sh, w, hte_c), y)))
    Xa = c["Xtr"][a]; ck_ = (a, seed)
    if ck_ not in _PCA9:
        for o_ in [k_ for k_ in _PCA9 if k_[1] != seed]: del _PCA9[o_]
        Xf = Xa.reshape(-1, Xa.shape[-1]); _PCA9[ck_] = np.linalg.svd(Xf - Xf.mean(0), full_matrices=False)[2][:max(E9_KS)].copy()
    Vt = _PCA9[ck_]
    for k in E9_KS:
        kk = min(k, Vt.shape[0]); V = Vt[:kk].T.astype(np.float32); br = Bridge("ridge", Xa @ V, c["Xtr"][b], seed)
        rows.append(dict(study="info", param=f"k={k}", mech="bridge_pca", **metrics(head_probs(br(c["Xte"][a] @ V), c["probe"][b]), y)))
    rows.append(dict(study="info", param="receiver", mech="receiver_alone", **metrics(c["pte"][b], y)))
    return [dict(src=a, rcv=b, seed=seed, **r) for r in rows]

def e9_unit_budget(c, a, b, seed):
    y = c["y"]["arce"]; rows = []; hte = c["pte"][a].argmax(1)
    for n in E9_NS:
        ytr = c["ytr"][:n]; Xb = c["Xtr"][b][:n]; l2 = auto_l2(Xb, ytr, seed); wr = fit_head(Xb, ytr, l2=l2, seed=seed)
        res = {"receiver_alone": head_probs(c["Xte"][b], wr)}
        sh, w = e9_hint_head(c, a, b, n, c["oof"][a].argmax(1), seed); res["text_hint"] = e9_hint_test(c, b, sh, w, hte)
        wk = fit_head(Xb, soft=c["oof"][a][:n], l2=l2, seed=seed); res["kd"] = head_probs(c["Xte"][b], wk)                          # Exp. 4 definition (soft targets only)
        wk = fit_head(Xb, soft=0.5 * np.eye(4)[ytr] + 0.5 * c["oof"][a][:n], l2=l2, seed=seed); res["kd_gold"] = head_probs(c["Xte"][b], wk)   # Exp. 5 gold regime: n gold labels + soft targets
        br = Bridge("ridge", c["Xtr"][a][:n], Xb, seed); res["bridge_ridge"] = head_probs(br(c["Xte"][a]), wr)
        rows += [dict(study="budget", param=f"n={n}", mech=m, **metrics(P, y)) for m, P in res.items()]
    return [dict(src=a, rcv=b, seed=seed, **r) for r in rows]

def e9_unit_tasks(c, a, b, seed):
    """Text hint (described construction), receiver alone and source alone on three test sets; the predictors stay the ARC-Easy validation ones."""
    rows = []; hy = c["oof"][a].argmax(1); n = len(hy); sh, w = e9_hint_head(c, a, b, n, hy, seed)
    for t in ["arce"] + E9_TASKS_EXTRA:
        yt = c["y"][t]; Pa = head_probs(c["std"][a](c["F"][a][t]), c["probe"][a]); Pb = head_probs(c["std"][b](c["F"][b][t]), c["probe"][b])
        res = {"source_alone": Pa, "receiver_alone": Pb, "text_hint": e9_hint_test_split(c, b, sh, w, Pa.argmax(1), t)}
        rows += [dict(src=a, rcv=b, seed=seed, study="tasks", param=t, mech=m, **metrics(P, yt)) for m, P in res.items()]
    return rows
def e9_hint_test_split(c, b, sh, w, hint_idx, task, mode=None):
    return head_probs(sh(hint_rows(c["FH"][b][task], hint_idx, mode or E9_HINT_MODE)), w)

E9_STUDIES = {"seeds": (e9_unit_seeds, E9_SEEDS), "info": (e9_unit_info, E9_SEEDS_B), "budget": (e9_unit_budget, E9_SEEDS_B), "tasks": (e9_unit_tasks, E9_SEEDS_B)}

def e9_run(data, study):
    fn, seeds = E9_STUDIES[study]; rp = f"{BASE9}/results9_{study}.csv"; pp = f"{BASE9}/predictors9_{study}.csv"
    rows = pd.read_csv(rp).to_dict("records") if os.path.exists(rp) else []; prow = pd.read_csv(pp).to_dict("records") if os.path.exists(pp) else []
    done = {(r["src"], r["rcv"], r["seed"]) for r in prow}; t0 = time.time()
    def save():
        pd.DataFrame(rows).to_csv(rp + ".tmp", index=False); os.replace(rp + ".tmp", rp); pd.DataFrame(prow).to_csv(pp + ".tmp", index=False); os.replace(pp + ".tmp", pp)
    for seed in seeds:
        todo = [(a, b) for a, b in itertools.permutations(KEYS9, 2) if (a, b, seed) not in done]
        if not todo: print(f"[exp9/{study}] seed {seed} already complete (resumed)"); continue
        c = e9_ctx(data, seed, study == "tasks")
        for i, (a, b) in enumerate(todo):
            prow.append(dict(src=a, rcv=b, seed=seed, **e9_pairinfo(c, a, b))); rows += fn(c, a, b, seed)
            if i % 7 == 6: save()
        save(); print(f"[exp9/{study}] seed {seed} done ({time.time()-t0:.0f}s)", flush=True)

def e9_lomo(D, xcols, ycol):
    """Leave-two-models-out exactly as in Experiments 4 and 8: pair (a, b) is predicted from a regression fitted on the pairs
    that involve neither a nor b. Returns (R^2, predictions, observed)."""
    D = D.reset_index(drop=True); yv = D[ycol].values.astype(float); pred = np.full(len(D), np.nan)
    for i, r in D.iterrows():
        m = ~D.src.isin([r.src, r.rcv]) & ~D.rcv.isin([r.src, r.rcv])
        if m.sum() >= 5: pred[i] = ols_pred(ols(D.loc[m, xcols].values, yv[m]), D.loc[[i], xcols].values)[0]
    ok = ~np.isnan(pred)
    return float(1 - ((yv[ok] - pred[ok]) ** 2).sum() / ((yv[ok] - yv[ok].mean()) ** 2).sum()), pd.Series(pred[ok]), pd.Series(yv[ok])

def e9_analyse(study):
    rp, pp = f"{BASE9}/results9_{study}.csv", f"{BASE9}/predictors9_{study}.csv"
    if not os.path.exists(rp): print(f"[exp9/{study}] no results yet"); return
    R, PR = pd.read_csv(rp), pd.read_csv(pp); L = [f"# Experiment 9 - {study}\n"]; rep = f"{BASE9}/report"
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    if study == "seeds":
        W_ = R.pivot_table(index=["src", "rcv", "seed"], columns="mech", values="acc").reset_index().merge(PR, on=["src", "rcv", "seed"])
        for m in ["text_hint", "kd", "kd_gold", "bridge_ridge", "text_hint_shuffled", "text_hint_asrun", "text_hint_asrun_shuffled"]: W_["gain_" + m] = W_[m] - W_.receiver_alone
        rows = []
        for s, d in W_.groupby("seed"):
            r2_, _, _ = e9_lomo(d.reset_index(drop=True), ["headroom"], "gain_text_hint"); r2g, _, _ = e9_lomo(d.reset_index(drop=True), ["gap"], "gain_text_hint")
            rho = sps.spearmanr(d.headroom, d.gain_text_hint)[0]; _, pm, yv = e9_lomo(d.reset_index(drop=True), ["headroom"], "gain_text_hint")
            rows.append(dict(seed=s, mean_gain_text=d.gain_text_hint.mean(), mean_gain_kd=d.gain_kd.mean(), mean_gain_kd_gold=d.gain_kd_gold.mean(), mean_gain_ridge=d.gain_bridge_ridge.mean(),
                             mean_gain_shuffled=d.gain_text_hint_shuffled.mean(), mean_gain_text_asrun=d.gain_text_hint_asrun.mean(), mean_gain_asrun_shuffled=d.gain_text_hint_asrun_shuffled.mean(),
                             spearman_headroom_gain_asrun=sps.spearmanr(d.headroom, d.gain_text_hint_asrun)[0], lomo_R2_headroom_asrun=e9_lomo(d.reset_index(drop=True), ["headroom"], "gain_text_hint_asrun")[0], pairs_gain_gt_1pt=int((d.gain_text_hint > WORTH).sum()), n_pairs=len(d),
                             spearman_headroom_gain=rho, lomo_R2_headroom=r2_, lomo_R2_gap=r2g,
                             lomo_AUC_headroom=auc(pm.values, (yv > WORTH).values)))
        T = pd.DataFrame(rows); L += ["## Per-seed results (ARC-Easy test, receiver-alone baseline)\n", md(T.round(4))]
        L.append(f"\nAcross seeds: mean text-hint gain {T.mean_gain_text.mean():.4f} (SD {T.mean_gain_text.std(ddof=1):.4f}); Spearman min {T.spearman_headroom_gain.min():.3f}; LOMO R2 (headroom) min {T.lomo_R2_headroom.min():.3f}.")
        L.append(f"Hypotheses: S2 (Spearman > 0.8 in every seed): {'SUPPORTED' if T.spearman_headroom_gain.min() > 0.8 else 'NOT SUPPORTED'}; S3 (LOMO R2 > 0.8 in every seed): {'SUPPORTED' if T.lomo_R2_headroom.min() > 0.8 else 'NOT SUPPORTED'}.")
        P = W_.groupby(["src", "rcv"], as_index=False).agg(g=("gain_text_hint", "mean"), sd=("gain_text_hint", "std"), h=("headroom", "mean"))
        L.append(f"\nPer-pair seed-to-seed SD of the text-hint gain: median {P.sd.median():.4f}, max {P.sd.max():.4f}. Seed-averaged Spearman(headroom, gain) = {sps.spearmanr(P.h, P.g)[0]:.3f}.")
        L.append("Main columns use the construction described in the paper (fixed hint = the source's answer; the receiver scores each candidate). '_asrun' columns reproduce the legacy construction of the Experiment 4/5 scripts (hint varies across the four rows; candidate fixed). See the LAYOUT NOTE in the code. Seeds 0 and 1 are the two seeds of the paper, so those rows are the corrected Experiment 4/5 numbers.")
        L.append("Compare these rows with the two original seeds of Experiment 4 (S1): a pooled gain within the range of the original per-seed means counts as stable.")
        T.to_csv(f"{rep}/E9_seeds_table.csv", index=False)
        L.append("\nKD: `kd` = source soft targets only (Experiment 4 definition); `kd_gold` = 0.5 gold + 0.5 source soft targets (Experiment 5 gold regime).")
        if EXP4:                                                           # automatic reproduction check against the original runs (same recipe: expect ~0 difference)
            L.append("\n## Reproduction check against the original Experiment 4/5 output (ARC-Easy, seeds 0 and 1)\n")
            for fn, key, prs in [("results4.csv", "mech", [("receiver_alone", "receiver_alone"), ("kd", "kd"), ("bridge_ridge", "bridge_ridge"), ("text_hint_asrun", "text_hint")]),
                                 ("results5.csv", "arm", [("kd_gold", "kd_gold"), ("text_hint_asrun", "text_hint_gold"), ("receiver_alone", "receiver_gold")])]:
                pth = f"{EXP4}/{fn}"
                if not os.path.exists(pth): L.append(f"- {fn}: not found in the Exp-4 output, skipped"); continue
                r_ = pd.read_csv(pth); r_ = r_[r_.task == "arce"]
                for mine_m, e_m in prs:
                    e_ = r_[r_[key] == e_m].set_index(["src", "rcv", "seed"]).acc.rename("e"); m_ = R[R.mech == mine_m].set_index(["src", "rcv", "seed"]).acc.rename("m")
                    j_ = pd.concat([e_, m_], axis=1).dropna(); L.append(f"- `{mine_m}` vs {fn} `{e_m}`: {len(j_)} cells, max abs difference {float((j_.e - j_.m).abs().max()) if len(j_) else float('nan'):.4f}")
    elif study == "info":
        d = R.merge(PR, on=["src", "rcv", "seed"]); rec = d[d.mech == "receiver_alone"].set_index(["src", "rcv", "seed"]).acc
        d = d[d.mech != "receiver_alone"].copy(); d["gain"] = d.acc - d.set_index(["src", "rcv", "seed"]).index.map(rec).values
        d["tercile"] = pd.qcut(d.headroom.rank(method="first"), 3, labels=["low", "mid", "high"])
        A = d[d.mech == "text_hint_corrupt"].assign(p=lambda x: x.param.str[2:].astype(float)); B = d[d.mech == "bridge_pca"].assign(k=lambda x: x.param.str[2:].astype(int))
        ta = A.pivot_table(index="p", columns="tercile", values="gain").assign(all=A.groupby("p").gain.mean()); tb = B.pivot_table(index="k", columns="tercile", values="gain").assign(all=B.groupby("k").gain.mean())
        L += ["## (a) Text-hint gain over the receiver alone vs hint-corruption probability p (rows) by headroom tercile\n", md(ta.round(4).reset_index()),
              "\n## (b) PCA-bottleneck ridge bridge: gain over the receiver alone vs bottleneck dimension k\n", md(tb.round(4).reset_index())]
        mono = bool((np.diff(ta["all"].values) <= 0.005).all()); L.append(f"\nI1 (gain falls with p, <=0.5 pt at p=1): {'SUPPORTED' if mono and ta['all'].iloc[-1] <= 0.005 else 'NOT SUPPORTED'}; I2 (bridge stays below the receiver for every k): {'SUPPORTED' if (tb['all'] < 0).all() else 'NOT SUPPORTED'}.")
        fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8)); ax[0].plot(ta.index, ta["all"], "o-", color="#1d3b5f")
        for t, c in zip(["low", "mid", "high"], ["#9ecae1", "#4292c6", "#08306b"]): ax[0].plot(ta.index, ta[t], "--", color=c, lw=1, label=f"{t} headroom")
        ax[0].set_xlabel("hint corruption probability p"); ax[0].set_ylabel("gain over receiver alone"); ax[0].legend(fontsize=7, frameon=False); ax[0].axhline(0, color="k", lw=0.5)
        ax[1].plot(range(len(tb)), tb["all"], "o-", color="#c0504d"); ax[1].set_xticks(range(len(tb))); ax[1].set_xticklabels(tb.index); ax[1].set_xlabel("bridge bottleneck k (PCA dims)"); ax[1].axhline(0, color="k", lw=0.5)
        for a_ in ax: a_.spines["top"].set_visible(False); a_.spines["right"].set_visible(False)
        fig.tight_layout(); fig.savefig(f"{rep}/fig_info.pdf"); ta.to_csv(f"{rep}/E9_info_corruption.csv"); tb.to_csv(f"{rep}/E9_info_bottleneck.csv")
    elif study == "tasks":
        d = R.pivot_table(index=["src", "rcv", "seed", "param"], columns="mech", values="acc").reset_index().merge(PR, on=["src", "rcv", "seed"]); d["gain"] = d.text_hint - d.receiver_alone
        G = d.groupby(["src", "rcv", "param"], as_index=False).agg(gain=("gain", "mean"), headroom=("headroom", "mean"), gap=("gap", "mean"))
        A = G[G.param == "arce"].reset_index(drop=True); beta = ols(A[["headroom"]].values, A.gain.values); rows = []
        for t in ["arce"] + E9_TASKS_EXTRA:
            Tt = G[G.param == t].reset_index(drop=True); r2l, pm, yv = e9_lomo(Tt, ["headroom"], "gain")
            pred = ols_pred(beta, Tt[["headroom"]].values); sse = ((Tt.gain.values - pred) ** 2).sum(); sst = ((Tt.gain.values - Tt.gain.mean()) ** 2).sum()
            rows.append(dict(task=t, mean_gain=Tt.gain.mean(), pairs_gain_gt_1pt=int((Tt.gain > WORTH).sum()), spearman_headroom_gain=sps.spearmanr(Tt.headroom, Tt.gain)[0],
                             within_task_LOMO_R2=r2l, ARCE_fit_predicts_task_R2=1 - sse / sst, ARCE_fit_predicts_task_spearman=sps.spearmanr(pred, Tt.gain)[0]))
        T = pd.DataFrame(rows); L += ["## Does the headroom regression fitted on ARC-Easy predict the gain on other test sets? (predictors always from ARC-Easy validation)\n", md(T.round(3))]
        ot = T[T.task != "arce"]; L.append(f"\nT1 (out-of-task Spearman > 0.6 on every other test set): {'SUPPORTED' if (ot.ARCE_fit_predicts_task_spearman > 0.6).all() else 'NOT SUPPORTED'}; T2 (the ARC-Easy regression beats the task mean, R2 > 0): {'SUPPORTED' if (ot.ARCE_fit_predicts_task_R2 > 0).all() else 'NOT SUPPORTED'}.")
        fig, ax = plt.subplots(figsize=(3.6, 2.8))
        for t, c_ in zip(["arce"] + E9_TASKS_EXTRA, ["#1d3b5f", "#c0504d", "#2a9d8f"]): q = G[G.param == t]; ax.scatter(q.headroom, q.gain, s=8, color=c_, label=t)
        ax.axhline(0, color="k", lw=0.5); ax.set_xlabel("headroom (ARC-Easy validation)"); ax.set_ylabel("text-hint gain"); ax.legend(fontsize=7, frameon=False); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        fig.tight_layout(); fig.savefig(f"{rep}/fig_tasks.pdf"); T.to_csv(f"{rep}/E9_tasks_table.csv", index=False)
    else:
        d = R.merge(PR, on=["src", "rcv", "seed"]); d["n"] = d.param.str[2:].astype(int)
        piv = d.pivot_table(index=["src", "rcv", "seed", "n", "headroom"], columns="mech", values="acc").reset_index()
        for m in ["text_hint", "kd", "kd_gold", "bridge_ridge"]: piv["gain_" + m] = piv[m] - piv.receiver_alone
        T = piv.groupby("n")[["receiver_alone", "text_hint", "kd", "kd_gold", "bridge_ridge", "gain_text_hint", "gain_kd", "gain_kd_gold", "gain_bridge_ridge"]].mean()
        T["spearman_headroom_gain"] = [sps.spearmanr(g.headroom, g.gain_text_hint)[0] for _, g in piv.groupby("n")]
        T["order_text>kd>bridge"] = (T.gain_text_hint > T.gain_kd_gold) & (T.gain_kd_gold > T.gain_bridge_ridge)   # KD = gold regime (n gold labels), as Exp. 5
        L += ["## Mean accuracy and gain over the receiver alone vs number of labelled items (same n for every method)\n", md(T.round(4).reset_index())]
        L.append(f"\nB1 (ordering text hint > KD(gold regime) > bridge at every n where the text hint gains; `kd` without gold labels is reported alongside): {('NOT TESTABLE (the text hint never gains)' if not (T.gain_text_hint > 0).any() else ('SUPPORTED' if T[T.gain_text_hint > 0]['order_text>kd>bridge'].all() else 'NOT SUPPORTED'))}; B2 (Spearman > 0 at every n): {'SUPPORTED' if (T.spearman_headroom_gain > 0).all() else 'NOT SUPPORTED'}.")
        fig, ax = plt.subplots(figsize=(3.6, 2.8))
        for m, c in [("gain_text_hint", "#1d3b5f"), ("gain_kd_gold", "#c0504d"), ("gain_kd", "#e6a09e"), ("gain_bridge_ridge", "#888888")]: ax.plot(T.index, T[m], "o-", color=c, label=m[5:])
        ax.set_xscale("log"); ax.axhline(0, color="k", lw=0.5); ax.set_xlabel("labelled items n"); ax.set_ylabel("gain over receiver alone"); ax.legend(fontsize=7, frameon=False)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False); fig.tight_layout(); fig.savefig(f"{rep}/fig_budget.pdf"); T.to_csv(f"{rep}/E9_budget_table.csv")
    open(f"{rep}/E9_{study}_report.md", "w").write("\n".join(L)); print("\n".join(L))

def e9_zip():
    with zipfile.ZipFile(f"{BASE9}/exp9_results.zip", "w") as z:
        for f in glob.glob(f"{BASE9}/*.csv") + glob.glob(f"{BASE9}/report/*"): z.write(f, os.path.relpath(f, BASE9))
    print(f"\nWrote {BASE9}/exp9_results.zip - send this file back.")


# ####################################################################################
# ####### EXPERIMENT 3c (GPU): re-stabilised trained projector, more seeds, and a diagnosis of the collapsed runs
# ####################################################################################
# Multiple-choice only (ARC-Easy training; ARC-Challenge and SciQ-MCQ as transfer), same pairs / data sizes as Experiment 3.
#   Main run  : recipe "stable" on six pairs x seeds {0,1,2} x arms prompt_only, proj_shuf, proj, text_hint (matched supervision).
#   Diagnosis : on the collapsed pair (TinyLlama -> Pythia-410M), seed 0, arms proj_shuf and proj, recipes that change
#               one factor at a time: base (the original Exp. 3 recipe), lr_only, warm_only, cosine_only, scale_only, init_only, std_only (per-dimension
#               standardisation of the source features; the original used only a LayerNorm), clip_wd_only, and stable (all changes together).
# Recipes (what was NOT tried in Exp. 3: lower learning rate, warm-up, cosine decay, smaller prefix scale, small last-layer init).
# Logged per run: first/last training loss, mean grad-norm, prefix-to-embedding norm ratio, number of non-finite steps.
# Pre-specified: P1 recipe "stable" removes the chance-level (<0.30) runs of proj_shuf; P2 proj - proj_shuf > 0 in the pooled data
# (source information is used); P3 proj - text_hint is reported two-sided; P4 diagnosis: the original instability is
# explained by one factor if that single-factor recipe already restores proj_shuf to the matched prompt_only level.
P3_PAIRS  = [("qwen05", "qwen15"), ("qwen15", "qwen05"), ("smol360", "qwen05"), ("qwen05", "tiny11"), ("tiny11", "pythia410"), ("pythia410", "smol360")]
P3_SEEDS  = [0, 1, 2]
P3_ABL_PAIR, P3_ABL_SEED = ("tiny11", "pythia410"), 0
P3_RECIPES = {
    "base":      dict(lr=1e-3, warm=0.0, cosine=False, scale=3.0, last_init=1.0, clip=1.0, wd=0.0, std_in=False),
    "lr_only":   dict(lr=3e-4, warm=0.0, cosine=False, scale=3.0, last_init=1.0, clip=1.0, wd=0.0, std_in=False),
    "warm_only": dict(lr=1e-3, warm=0.1, cosine=False, scale=3.0, last_init=1.0, clip=1.0, wd=0.0, std_in=False),     # warm-up only
    "cosine_only": dict(lr=1e-3, warm=0.0, cosine=True, scale=3.0, last_init=1.0, clip=1.0, wd=0.0, std_in=False),
    "scale_only": dict(lr=1e-3, warm=0.0, cosine=False, scale=1.0, last_init=1.0, clip=1.0, wd=0.0, std_in=False),    # smaller prefix scale only
    "init_only": dict(lr=1e-3, warm=0.0, cosine=False, scale=3.0, last_init=0.1, clip=1.0, wd=0.0, std_in=False),     # small last-layer init only
    "clip_wd_only": dict(lr=1e-3, warm=0.0, cosine=False, scale=3.0, last_init=1.0, clip=0.5, wd=0.01, std_in=False),
    "std_only":  dict(lr=1e-3, warm=0.0, cosine=False, scale=3.0, last_init=1.0, clip=1.0, wd=0.0, std_in=True),     # per-dimension standardisation of the source features
    "stable":    dict(lr=3e-4, warm=0.1, cosine=True,  scale=1.0, last_init=0.1, clip=0.5, wd=0.01, std_in=True),
}
P3_ABL_RECIPES = ["base", "lr_only", "warm_only", "cosine_only", "scale_only", "init_only", "std_only", "clip_wd_only"]   # every factor that "stable" changes, one at a time
P3_PO_RECIPES  = {"base", "warm_only", "cosine_only", "clip_wd_only"}   # recipes that change the prompt_only run too (lr/scale/init/std_in do not touch it): matched prompt_only reference
P3_N_TRAIN, P3_N_TEST, P3_K, P3_EPOCHS, P3_BS, P3_LR_PROMPT, P3_TIME_H = 1500, 500, 4, 2, 8, 5e-3, 8.5
if SMOKE: P3_PAIRS, P3_SEEDS, P3_N_TRAIN, P3_N_TEST, P3_EPOCHS = [("smol360", "qwen05")], [0], 64, 32, 1
E3C = f"/kaggle/working/exp3c{SFX}" if os.path.exists("/kaggle") else os.path.abspath(f"./exp3c{SFX}")
for d_ in ["features", "report"]: os.makedirs(f"{E3C}/{d_}", exist_ok=True)
restore_from("exp3c", E3C)
P3_ARMS = [("prompt_only", "prompt_only", False), ("proj_shuf", "proj_shuf", False), ("proj", "proj", False), ("text_hint", "prompt_only", True)]

def p3_data():
    p = f"{E3C}/data.json"
    if os.path.exists(p): return json.load(open(p))
    from datasets import load_dataset
    rng = np.random.RandomState(0)
    def arc(cfg, split):
        try: ds = load_dataset("allenai/ai2_arc", cfg, split=split)
        except Exception: ds = load_dataset("ai2_arc", cfg, split=split)
        out = []
        for r in ds:
            t, l = r["choices"]["text"], r["choices"]["label"]
            if len(t) == 4 and r["answerKey"] in l: out.append(dict(q=r["question"][:1200], c=[x[:300] for x in t], y=l.index(r["answerKey"])))
        return out
    try: ds = load_dataset("allenai/sciq", split="test")
    except Exception: ds = load_dataset("sciq", split="test")
    sq = []
    for r in ds:
        c = [r["correct_answer"], r["distractor1"], r["distractor2"], r["distractor3"]]; pm = rng.permutation(4)
        sq.append(dict(q=r["question"][:1200], c=[c[i][:300] for i in pm], y=int(np.where(pm == 0)[0][0])))
    sub = lambda items, n: [items[i] for i in rng.permutation(len(items))[:n]]
    data = {"mcq_train": sub(arc("ARC-Easy", "train"), P3_N_TRAIN), "arce": sub(arc("ARC-Easy", "test"), P3_N_TEST),
            "arcc": sub(arc("ARC-Challenge", "test"), P3_N_TEST), "sciq_mcq": sub(sq, P3_N_TEST)}
    json.dump(data, open(p, "w")); return data

def p3_mcq_prompt(it, hint=None):
    s = f"Question: {it['q']}\n" + "".join(f"{l}. {c}\n" for l, c in zip("ABCD", it["c"]))
    return s + (f"A peer model suggests: {hint}\n" if hint else "") + "Answer:"

def p3_run(data):
    import torch, torch.nn as nn, torch.nn.functional as F
    from transformers import AutoTokenizer, AutoModelForCausalLM
    dev = "cuda" if torch.cuda.is_available() else "cpu"; T0 = time.time()
    def load_lm(key):
        tok = AutoTokenizer.from_pretrained(MODELS_OLD[key]); tok.pad_token = tok.pad_token or tok.eos_token
        lm = AutoModelForCausalLM.from_pretrained(MODELS_OLD[key], torch_dtype=torch.float16).to(dev).eval(); lm.config.use_cache = False
        for p in lm.parameters(): p.requires_grad_(False)
        return tok, lm
    def free(*o): gc.collect(); torch.cuda.empty_cache()
    def encode(tok, t): return tok(t, add_special_tokens=True)["input_ids"][-400:]
    def letter_ids(tok): return [tok("Answer: " + l, add_special_tokens=False)["input_ids"][-1] for l in "ABCD"]
    def embed(lm, tok, ids_list, prefix):
        B, T = len(ids_list), max(len(x) for x in ids_list); ids = torch.full((B, T), tok.pad_token_id, dtype=torch.long); mask = torch.zeros((B, T), dtype=torch.long)
        for i, x in enumerate(ids_list): ids[i, :len(x)] = torch.tensor(x); mask[i, :len(x)] = 1
        ids, mask = ids.to(dev), mask.to(dev); emb = lm.get_input_embeddings()(ids)
        if prefix is not None: emb = torch.cat([prefix.to(emb.dtype), emb], 1); mask = torch.cat([torch.ones(B, prefix.shape[1], dtype=torch.long, device=dev), mask], 1)
        return emb, mask
    def mcq_logits(lm, tok, ids_list, prefix, lids):
        emb, mask = embed(lm, tok, ids_list, prefix); h = lm.base_model(inputs_embeds=emb, attention_mask=mask).last_hidden_state; K = 0 if prefix is None else prefix.shape[1]
        idx = torch.tensor([K + len(x) - 1 for x in ids_list], device=dev); return lm.get_output_embeddings()(h[torch.arange(len(ids_list), device=dev), idx])[:, lids].float()
    class PromptOnly(nn.Module):
        def __init__(s, Dr, K, std): super().__init__(); s.p = nn.Parameter(torch.randn(K, Dr) * std)
        def forward(s, f, B): return s.p.unsqueeze(0).expand(B, -1, -1)
    class Projector(nn.Module):
        def __init__(s, Ds, Dr, K, std, scale, last_init):
            super().__init__(); s.K, s.Dr, s.mult = K, Dr, std * scale; s.ln = nn.LayerNorm(Ds, elementwise_affine=False)
            s.net = nn.Sequential(nn.Linear(Ds, 1024), nn.GELU(), nn.Linear(1024, K * Dr))
            with torch.no_grad(): s.net[2].weight.mul_(last_init); s.net[2].bias.zero_()
        def forward(s, f, B): return s.net(s.ln(f)).view(f.shape[0], s.K, s.Dr) * s.mult
    @torch.no_grad()
    def src_feats(lm, tok, texts, bs=16):
        L = int(round(LAYER_FRAC * lm.config.num_hidden_layers)); out = []
        for i in range(0, len(texts), bs):
            emb, mask = embed(lm, tok, [encode(tok, t) for t in texts[i:i + bs]], None)
            hs = lm.base_model(inputs_embeds=emb, attention_mask=mask, output_hidden_states=True).hidden_states[L].float(); mk_ = mask.unsqueeze(-1).bool(); m = mk_.float(); out.append((torch.where(mk_, hs, torch.zeros_like(hs)).sum(1) / m.sum(1)).clamp(-6e4, 6e4).cpu().numpy())   # pads cannot create NaN (0*inf)
        return np.concatenate(out).astype(np.float32)
    def cache(key):
        p = f"{E3C}/features/{key}_cache.npz"
        if os.path.exists(p): z = np.load(p, allow_pickle=True); return {k: z[k] for k in z.files}
        print(f"[3c cache] {key}"); tok, lm = load_lm(key); lids = letter_ids(tok); C = {}
        for sp in ["mcq_train", "arce", "arcc", "sciq_mcq"]:
            texts = [p3_mcq_prompt(it) for it in data[sp]]; C[f"feat_{sp}"] = src_feats(lm, tok, texts); preds = []
            with torch.no_grad():
                for i in range(0, len(texts), 16):
                    lg = mcq_logits(lm, tok, [encode(tok, t) for t in texts[i:i + 16]], None, lids)
                    assert torch.isfinite(lg).all(), f"non-finite zero-shot logits for {key} (fp16 overflow): load this model in float32 (load_lm) or drop it from P3_PAIRS"
                    preds += lg.argmax(1).tolist()
            C[f"pred_{sp}"] = np.array(preds)
        assert all(np.isfinite(v).all() for k_, v in C.items() if k_.startswith("feat_")), f"non-finite source features for {key} (fp16 overflow): load this model in float32 (load_lm)"
        np.savez(p, **C); del lm; free(); return C
    def feat_tensor(Cs, sp, rec):
        f = Cs[f"feat_{sp}"]
        if rec.get("std_in"): tr_ = Cs["feat_mcq_train"]; f = (f - tr_.mean(0)) / (tr_.std(0) + 1e-6)      # statistics of the training split only
        return torch.tensor(f.astype(np.float32))
    def train_arm(lm, tok, kind, hint_arm, Cs, seed, rec):
        torch.manual_seed(seed); rng = np.random.RandomState(seed); Dr = lm.get_input_embeddings().embedding_dim; std = lm.get_input_embeddings().weight.float().std().item(); lids = letter_ids(tok)
        items = data["mcq_train"]; n = len(items); pool = rng.permutation(n)[:P3_N_TRAIN] if n > P3_N_TRAIN else np.arange(n)
        feats = feat_tensor(Cs, "mcq_train", rec) if kind != "prompt_only" else None
        mod = (Projector(feats.shape[1], Dr, P3_K, std, rec["scale"], rec["last_init"]) if feats is not None else PromptOnly(Dr, P3_K, std)).to(dev)
        lr = rec["lr"] if feats is not None else P3_LR_PROMPT; opt = torch.optim.AdamW(mod.parameters(), lr=lr, weight_decay=rec["wd"])
        total = P3_EPOCHS * math.ceil(len(pool) / P3_BS); wu = max(1, int(rec["warm"] * total))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (min(1.0, (s + 1) / wu) if rec["warm"] > 0 else 1.0) * (0.5 * (1 + math.cos(math.pi * min(1.0, s / total))) if rec["cosine"] else 1.0))
        try: scaler = torch.amp.GradScaler("cuda", init_scale=2**10)
        except Exception: scaler = torch.cuda.amp.GradScaler(init_scale=2**10)
        shuf = rng.permutation(n); losses, gns, bad, skipped = [], [], 0, 0
        for ep in range(P3_EPOCHS):
            order = rng.permutation(pool)
            for i in range(0, len(order), P3_BS):
                idx = order[i:i + P3_BS]; B = len(idx); f = None if feats is None else feats[idx if kind == "proj" else shuf[idx]].to(dev)
                with torch.autocast("cuda", dtype=torch.float16):
                    prefix = mod(f, B); ids = [encode(tok, p3_mcq_prompt(items[j], "ABCD"[int(Cs["pred_mcq_train"][j])] if hint_arm else None)) for j in idx]
                    loss = F.cross_entropy(mcq_logits(lm, tok, ids, prefix, lids), torch.tensor([items[j]["y"] for j in idx], device=dev))
                if not torch.isfinite(loss): bad += 1; opt.zero_grad(set_to_none=True); sched.step(); continue
                scaler.scale(loss).backward(); scaler.unscale_(opt); gn = float(torch.nn.utils.clip_grad_norm_(mod.parameters(), rec["clip"]))
                sc0 = scaler.get_scale(); scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad(set_to_none=True)
                if scaler.get_scale() < sc0: skipped += 1                      # the step was skipped because of inf/NaN gradients
                losses.append(float(loss)); gns.append(gn) if math.isfinite(gn) else None
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            f = None if feats is None else feats[:16].to(dev); pn = float(mod(f, 16).float().norm(dim=-1).mean())
        en = float(lm.get_input_embeddings().weight.float().norm(dim=-1).mean()); q = max(1, len(losses) // 5)
        diag = dict(loss_first=float(np.mean(losses[:q])) if losses else np.nan, loss_last=float(np.mean(losses[-q:])) if losses else np.nan,
                    gradnorm_mean=float(np.mean(gns)) if gns else np.nan, prefix_norm_ratio=pn / en, nonfinite_steps=bad, skipped_steps=skipped)
        return mod, diag
    @torch.no_grad()
    def evaluate(lm, tok, mod, kind, hint_arm, Cs, seed, rec):
        lids = letter_ids(tok); res = {}; mod.eval()
        for sp in ["arce", "arcc", "sciq_mcq"]:
            items = data[sp]; feats = feat_tensor(Cs, sp, rec) if kind != "prompt_only" else None; perm = np.random.RandomState(seed + 99).permutation(len(items)); correct = []
            for i in range(0, len(items), 8):
                idx = list(range(i, min(i + 8, len(items)))); f = None if feats is None else feats[idx if kind == "proj" else perm[idx]].to(dev)
                with torch.autocast("cuda", dtype=torch.float16):
                    prefix = mod(f, len(idx)); ids = [encode(tok, p3_mcq_prompt(items[j], "ABCD"[int(Cs[f"pred_{sp}"][j])] if hint_arm else None)) for j in idx]
                    correct += (mcq_logits(lm, tok, ids, prefix, lids).argmax(1).cpu().numpy() == np.array([items[j]["y"] for j in idx])).astype(float).tolist()
            res[sp] = float(np.mean(correct))
        return res
    rp = f"{E3C}/results3c.csv"; rows = pd.read_csv(rp).to_dict("records") if os.path.exists(rp) else []; done = {(r["src"], r["rcv"], r["seed"], r["recipe"], r["arm"]) for r in rows}
    jobs = [(a, b, s, "stable", P3_ARMS) for s in P3_SEEDS for a, b in P3_PAIRS]
    if not SMOKE: jobs += [(P3_ABL_PAIR[0], P3_ABL_PAIR[1], P3_ABL_SEED, r_, [x for x in P3_ARMS if x[0] in (("prompt_only", "proj_shuf", "proj") if r_ in P3_PO_RECIPES else ("proj_shuf", "proj"))]) for r_ in P3_ABL_RECIPES]
    keys = sorted({k for a, b, *_ in jobs for k in (a, b)}); C = {k: cache(k) for k in keys}; cur = None; tok = lm = None
    for a, b, seed, recipe, arms in jobs:
        for arm, kind, hint in arms:
            if (a, b, seed, recipe, arm) in done: continue
            if (time.time() - T0) / 3600 > P3_TIME_H: print("[3c] time budget reached; re-run to resume"); return
            if cur != b:
                if lm is not None: del lm; free()
                tok, lm = load_lm(b); cur = b
            t1 = time.time(); mod, dg = train_arm(lm, tok, kind, hint, C[a], seed, P3_RECIPES[recipe]); res = evaluate(lm, tok, mod, kind, hint, C[a], seed, P3_RECIPES[recipe])
            for t, v in res.items(): rows.append(dict(src=a, rcv=b, seed=seed, recipe=recipe, arm=arm, task=t, acc=v, train_s=time.time() - t1, **dg))
            done.add((a, b, seed, recipe, arm)); pd.DataFrame(rows).to_csv(rp + ".tmp", index=False); os.replace(rp + ".tmp", rp)
            print(f"[3c] {a}->{b} seed{seed} {recipe} {arm}: {res} loss {dg['loss_first']:.3f}->{dg['loss_last']:.3f} ({time.time()-t1:.0f}s)", flush=True)
        # zero-shot references are free: they come from the cached predictions
    for a, b in set((a, b) for a, b, *_ in jobs):
        for who, k in (("zs_source", a), ("zs_receiver", b)):
            for t in ["arce", "arcc", "sciq_mcq"]:
                key = (a, b, -1, "none", who)
                acc = float(np.mean(C[k][f"pred_{t}"] == np.array([it["y"] for it in data[t]])))
                if not any(r["src"] == a and r["rcv"] == b and r["arm"] == who and r["task"] == t for r in rows): rows.append(dict(src=a, rcv=b, seed=-1, recipe="none", arm=who, task=t, acc=acc))
    pd.DataFrame(rows).to_csv(rp, index=False)

def p3_analyse():
    rp = f"{E3C}/results3c.csv"
    if not os.path.exists(rp): print("[3c] no results yet"); return
    R = pd.read_csv(rp); L = ["# Experiment 3c - re-stabilised trained projector (multiple choice)\n"]; rep = f"{E3C}/report"
    def cboot(clusters, n=N_BOOT, seed=0):
        rs = np.random.RandomState(seed); arr = [np.asarray(c) for c in clusters]; k = len(arr)
        m = [np.mean(np.concatenate([arr[i] for i in rs.randint(0, k, k)])) for _ in range(n)]; return float(np.mean(np.concatenate(arr))), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))
    S = R[(R.recipe == "stable")].copy(); S["pair"] = S.src + ">" + S.rcv; rows = []
    for arm in ["prompt_only", "proj_shuf", "proj", "text_hint"]:
        r = {"arm": arm}
        for t in ["arce", "arcc", "sciq_mcq"]:
            g = S[(S.arm == arm) & (S.task == t)].groupby("pair").acc.apply(list)
            if len(g): mu, lo, hi = cboot(g.values); r[t] = f"{mu:.3f} [{lo:.3f},{hi:.3f}]"
        rows.append(r)
    L += ["## Accuracy by arm, recipe 'stable' (mean over pairs and seeds, 95% pair-cluster bootstrap CI)\n", md(pd.DataFrame(rows))]
    P = S.pivot_table(index=["pair", "seed", "task"], columns="arm", values="acc").reset_index(); rows = []
    for t in ["arce", "arcc", "sciq_mcq"]:
        for a_, b_ in [("proj", "prompt_only"), ("proj", "proj_shuf"), ("proj", "text_hint"), ("text_hint", "prompt_only"), ("proj_shuf", "prompt_only")]:
            if a_ in P and b_ in P:
                d = P[P.task == t].assign(d=lambda x: x[a_] - x[b_]).dropna(subset=["d"]).groupby("pair").d.apply(list); mu, lo, hi = cboot(d.values)
                rows.append(dict(task=t, contrast=f"{a_} - {b_}", diff=round(mu, 4), ci_lo=round(lo, 4), ci_hi=round(hi, 4), pairs_positive=int((d.apply(np.mean) > 0).sum()), n_pairs=len(d)))
    L += ["\n## Contrasts (recipe 'stable')\n", md(pd.DataFrame(rows))]
    chance = S[(S.task == "arce")].groupby(["arm"]).acc.apply(lambda x: int((x < 0.30).sum())); L.append(f"\nRuns at chance level (ARC-Easy accuracy < 0.30), recipe 'stable', by arm: {chance.to_dict()}. P1 (no chance-level proj_shuf run): {'SUPPORTED' if chance.get('proj_shuf', 0) == 0 else 'NOT SUPPORTED'}.")
    Dg = S[S.task == "arce"].groupby("arm")[[c_ for c_ in ["loss_first", "loss_last", "gradnorm_mean", "prefix_norm_ratio", "nonfinite_steps", "skipped_steps"] if c_ in S.columns]].mean(); L += ["\n## Training diagnostics, recipe 'stable' (means)\n", md(Dg.round(3).reset_index())]
    A = R[(R.src == P3_ABL_PAIR[0]) & (R.rcv == P3_ABL_PAIR[1]) & (R.seed == P3_ABL_SEED) & (R.recipe != "none") & (R.arm.isin(["prompt_only", "proj_shuf", "proj"]))]
    if len(A):
        A = A.assign(skipped_steps=A["skipped_steps"] if "skipped_steps" in A else np.nan)
        T = A.groupby(["recipe", "arm", "task"]).agg(acc=("acc", "mean"), loss_first=("loss_first", "mean"), loss_last=("loss_last", "mean"), gradnorm=("gradnorm_mean", "mean"), prefix_ratio=("prefix_norm_ratio", "mean"), nonfinite=("nonfinite_steps", "mean"), skipped=("skipped_steps", "mean")).reset_index()
        L += [f"\n## Diagnosis on {P3_ABL_PAIR[0]} -> {P3_ABL_PAIR[1]}, seed {P3_ABL_SEED}: one change at a time\n", md(T[T.task == "arce"].round(3))]
        ps = A[(A.arm == "proj_shuf") & (A.task == "arce")].set_index("recipe").acc; po = A[(A.arm == "prompt_only") & (A.task == "arce")].set_index("recipe").acc
        pr_ = {r_: round(float(po.get(r_, po.get("base", np.nan))), 3) for r_ in ps.index}
        L.append(f"\nP4: proj_shuf ARC-Easy accuracy by recipe: {ps.round(3).to_dict()}; matched prompt_only reference (the same recipe where it changes the prompt-only run, otherwise the base recipe): {pr_}. A single-factor recipe that brings proj_shuf up to its reference points to that factor as the cause of the instability (compare proj the same way). One pair, one seed: descriptive only.")
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(3.6, 2.8)); mu = S[S.task == "arce"].groupby("arm").acc.mean().reindex(["prompt_only", "proj_shuf", "proj", "text_hint"]); sd = S[S.task == "arce"].groupby("arm").acc.std().reindex(mu.index)
    ax.bar(range(4), mu.values, yerr=sd.values, color=["#bbbbbb", "#9ecae1", "#1d3b5f", "#c0504d"]); ax.set_xticks(range(4)); ax.set_xticklabels(["prompt\nonly", "proj\nshuffled", "proj", "text\nhint"], fontsize=7); ax.set_ylabel("ARC-Easy accuracy")
    ax.set_ylim(0.2, max(0.5, float(mu.max()) + 0.1)); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False); fig.tight_layout(); fig.savefig(f"{rep}/fig_proj_stable.pdf")
    Z = R[R.recipe == "none"]
    if len(Z): L += ["\n## Zero-shot references (cached predictions; mean over the pairs in the run)\n", md(Z.groupby(["arm", "task"]).acc.mean().unstack().round(3).reset_index())]
    open(f"{rep}/E3c_report.md", "w").write("\n".join(L)); print("\n".join(L))
    with zipfile.ZipFile(f"{E3C}/exp3c_results.zip", "w") as z:
        z.write(rp, "results3c.csv")
        for f in glob.glob(f"{rep}/*"): z.write(f, "report/" + os.path.basename(f))
    print(f"\nWrote {E3C}/exp3c_results.zip - send this file back.")

# ----------------------------------- MAIN ---------------------------------------------
if "exp7" in WANT:
    print("=" * 30, "EXPERIMENT 7", "=" * 30)
    if ANALYSE_ONLY: e7_analyse()
    else:
        data7 = e7_build_data(); truncation_report(data7)
        extract_big(data7)
        if not SMOKE: run_experiments(data7); e7_analyse()
if "exp8" in WANT:
    print("=" * 30, "EXPERIMENT 8", "=" * 30)
    data8 = e8_build_data()
    G8 = load_gens() if ANALYSE_ONLY else run_generation(data8)
    e8_analyse(data8, G8)
_studies = [s_ for s_ in ("seeds", "info", "budget", "tasks") if s_ in WANT]
if _studies:
    print("=" * 30, "EXPERIMENT 9:", ", ".join(_studies), "=" * 30)
    if SMOKE: print("[exp9] smoke mode: 3 models, first seed only, real Experiment-4 features")
    data9 = e7_build_data() if not ANALYSE_ONLY else None
    if "tasks" in _studies and not ANALYSE_ONLY:        # preflight: the tasks study needs arcc/sciq items and features from Exp. 4
        miss = [old_feat_path(k, s, h) for k in KEYS9 for s in E9_TASKS_EXTRA for h in (False, True) if not os.path.exists(old_feat_path(k, s, h))]
        if miss or not all(t in data9 for t in E9_TASKS_EXTRA):
            print(f"[exp9/tasks] SKIPPED: the Exp-4 output lacks {len(miss)} arcc/sciq feature files (e.g. {miss[:1]}) or the arcc/sciq items in data_full.json. The other studies continue.")
            _studies.remove("tasks")
    try:
        for s_ in _studies:
            try:
                if not ANALYSE_ONLY: e9_run(data9, s_)
                e9_analyse(s_)
            except Exception as e_:                                        # one failing study must not stop the others or the zip
                import traceback; traceback.print_exc(); print(f"[exp9/{s_}] FAILED ({type(e_).__name__}: {str(e_)[:200]}); the other studies continue", flush=True)
    finally:
        e9_zip()
if "proj" in WANT:
    print("=" * 30, "EXPERIMENT 3c", "=" * 30)
    if not ANALYSE_ONLY: p3_run(p3_data())
    p3_analyse()
