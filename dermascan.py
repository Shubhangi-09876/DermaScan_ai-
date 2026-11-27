"""
DermaScan-AI: Explainable Deep Learning for Skin Lesion Classification
=======================================================================
Single-file project: HAM10000 + PyTorch transfer learning (ResNet50 / EfficientNet-B0)
+ Grad-CAM explainability + retrieval-grounded (RAG) explanations + Gradio demo.

USAGE (run from the folder containing this file)
-----------------------------------------------
  python dermascan.py app      --weights efficientnet_b0_best.pt            # launch demo (FASTEST - no training)
  python dermascan.py eval     --weights efficientnet_b0_best.pt --data data   # test-set metrics + confusion matrix
  python dermascan.py train    --model efficientnet_b0 --data data          # train (slow on CPU!)
  python dermascan.py baseline --data data                                  # small CNN from scratch
  python dermascan.py svm      --data data                                  # classical ML baseline
  python dermascan.py gradcam  --weights efficientnet_b0_best.pt --image some.jpg

DATA LAYOUT (--data folder)
  Option A (raw HAM10000):  HAM10000_metadata(.csv) + all .jpg images anywhere inside the folder
  Option B (your cached zip): train.csv, val.csv, test.csv + the 224x224 .jpg files in the same folder
"""
import argparse
import glob
import json
import os
import random
import time

import numpy as np
import pandas as pd
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, roc_auc_score)
from sklearn.feature_extraction.text import TfidfVectorizer

# --------------------------------------------------------------------------- config
CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
C2I = {c: i for i, c in enumerate(CLASSES)}
FULL_NAMES = {
    "akiec": "Actinic keratosis / Bowen's disease (pre-cancerous)",
    "bcc": "Basal cell carcinoma (malignant)",
    "bkl": "Benign keratosis",
    "df": "Dermatofibroma (benign)",
    "mel": "Melanoma (malignant)",
    "nv": "Melanocytic nevus (common mole, benign)",
    "vasc": "Vascular lesion (benign)",
}
HIGH_RISK = {"mel", "bcc", "akiec"}
CONF_THRESHOLD = 0.60
IMG_SIZE = 224
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

EVAL_TF = transforms.Compose([transforms.Resize((IMG_SIZE, IMG_SIZE)), transforms.ToTensor(),
                              transforms.Normalize(MEAN, STD)])
TRAIN_TF = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
    transforms.RandomRotation(30),
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0)),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
    transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# --------------------------------------------------------------------------- data
def load_splits(data_dir, seed=SEED):
    """Return (train_df, val_df, test_df) with columns path, label, dx, lesion_id."""
    cached = [os.path.join(data_dir, f"{n}.csv") for n in ("train", "val", "test")]
    if all(os.path.exists(p) for p in cached):                      # Option B: cached zip layout
        out = []
        for p in cached:
            d = pd.read_csv(p)
            if "file" in d.columns:
                d["path"] = d["file"].map(lambda f: os.path.join(data_dir, f))
            d["label"] = d["dx"].map(C2I)
            out.append(d.reset_index(drop=True))
        return tuple(out)

    meta_files = [f for f in os.listdir(data_dir) if f.startswith("HAM10000_metadata")]   # Option A: raw
    if not meta_files:
        raise FileNotFoundError(f"No HAM10000_metadata file or train/val/test.csv found in '{data_dir}'")
    meta = pd.read_csv(os.path.join(data_dir, meta_files[0]), sep=None, engine="python")
    paths = {os.path.splitext(os.path.basename(p))[0]: p
             for p in glob.glob(os.path.join(data_dir, "**", "*.jpg"), recursive=True)}
    meta["path"] = meta["image_id"].map(paths)
    meta = meta.dropna(subset=["path"]).reset_index(drop=True)
    if meta.empty:
        raise FileNotFoundError("Metadata found but no matching .jpg images - did you extract the image zips?")
    meta["label"] = meta["dx"].map(C2I)

    # split by LESION so the same lesion never appears in two splits (no leakage)
    from sklearn.model_selection import train_test_split
    les = meta.drop_duplicates("lesion_id")[["lesion_id", "dx"]]
    tr_l, tmp_l = train_test_split(les, test_size=0.30, stratify=les["dx"], random_state=seed)
    va_l, te_l = train_test_split(tmp_l, test_size=0.50, stratify=tmp_l["dx"], random_state=seed)
    pick = lambda ids: meta[meta.lesion_id.isin(ids.lesion_id)].reset_index(drop=True)
    return pick(tr_l), pick(va_l), pick(te_l)


class SkinDataset(Dataset):
    def __init__(self, df, tf):
        self.paths, self.labels, self.tf = df["path"].tolist(), df["label"].tolist(), tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.tf(Image.open(self.paths[i]).convert("RGB")), self.labels[i]


def make_loader(df, tf, batch, shuffle, workers):
    return DataLoader(SkinDataset(df, tf), batch_size=batch, shuffle=shuffle, num_workers=workers)


def class_weights(train_df):
    counts = np.bincount(train_df["label"], minlength=len(CLASSES))
    w = len(train_df) / (len(CLASSES) * np.maximum(counts, 1))
    return torch.tensor(w, dtype=torch.float32)


# --------------------------------------------------------------------------- models
class BaselineCNN(nn.Module):
    """Small CNN trained from scratch (benchmark)."""

    def __init__(self, num_classes=7):
        super().__init__()

        def block(cin, cout):
            return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout),
                                 nn.ReLU(inplace=True), nn.MaxPool2d(2))
        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, 256))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(0.5), nn.Linear(256, num_classes))

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


def build_model(name, pretrained=False):
    n = len(CLASSES)
    if name == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.DEFAULT if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, n)
        head = m.fc
    elif name == "efficientnet_b0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, n)
        head = m.classifier
    elif name == "baseline":
        m = BaselineCNN(n)
        head = m.classifier
    else:
        raise ValueError(f"Unknown model '{name}'")
    return m.to(DEVICE), head


def target_layer(name, model):
    return model.layer4[-1] if name == "resnet50" else model.features[-1]


def load_trained(name, weights):
    if not os.path.exists(weights):
        raise FileNotFoundError(
            f"Weights file '{weights}' not found. Download it from your Google Drive "
            f"(it was saved there as {name}_best.pt) and put it next to dermascan.py.")
    m, _ = build_model(name)
    m.load_state_dict(torch.load(weights, map_location=DEVICE))
    return m.eval()


# --------------------------------------------------------------------------- train / eval
@torch.no_grad()
def run_eval(model, loader, criterion=None):
    model.eval()
    total, preds, labels, probs = 0.0, [], [], []
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        out = model(x)
        if criterion is not None:
            total += criterion(out, y).item() * x.size(0)
        preds += out.argmax(1).cpu().tolist()
        labels += y.cpu().tolist()
        probs += torch.softmax(out, 1).cpu().tolist()
    return total / len(loader.dataset), preds, labels, np.array(probs)


def report(labels, preds, probs, title):
    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, average="macro")
    try:
        auc = roc_auc_score(labels, probs, multi_class="ovr", average="macro", labels=list(range(len(CLASSES))))
    except ValueError:
        auc = float("nan")
    print(f"\n=== {title} | accuracy {acc:.3f} | macro-F1 {f1:.3f} | macro ROC-AUC {auc:.3f}")
    print(classification_report(labels, preds, labels=list(range(len(CLASSES))),
                                target_names=CLASSES, digits=3, zero_division=0))
    return {"accuracy": acc, "macro_f1": f1, "roc_auc": auc}


def save_confusion(labels, preds, title, fname):
    cm = confusion_matrix(labels, preds, labels=list(range(len(CLASSES))))
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASSES)))
    ax.set_yticks(range(len(CLASSES)))
    ax.set_xticklabels(CLASSES)
    ax.set_yticklabels(CLASSES)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(fname, dpi=150)
    plt.close(fig)
    print("saved", fname)


def train_cmd(args):
    seed_everything()
    print("Device:", DEVICE)
    if DEVICE.type == "cpu" and args.model != "baseline":
        print("WARNING: training a pretrained network on CPU is very slow (hours). "
              "Use --max-train 1500 --epochs 2 for a quick demo, or train on Colab's GPU.")
    train_df, val_df, test_df = load_splits(args.data)
    if args.max_train and len(train_df) > args.max_train:
        train_df = train_df.sample(args.max_train, random_state=0).reset_index(drop=True)
    print(f"train {len(train_df)} | val {len(val_df)} | test {len(test_df)}")

    tl = make_loader(train_df, TRAIN_TF, args.batch, True, args.workers)
    vl = make_loader(val_df, EVAL_TF, args.batch, False, args.workers)
    criterion = nn.CrossEntropyLoss(weight=class_weights(train_df).to(DEVICE))

    model, head = build_model(args.model, pretrained=(args.model != "baseline"))
    out_path = args.out or f"{args.model}_best.pt"
    best, history = 0.0, []

    def run_phase(n_epochs, params, lr, phase):
        nonlocal best
        opt = torch.optim.Adam(params, lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(n_epochs, 1)) if phase == "finetune" else None
        for e in range(1, n_epochs + 1):
            t0, total = time.time(), 0.0
            model.train()
            for x, y in tl:
                x, y = x.to(DEVICE), y.to(DEVICE)
                opt.zero_grad()
                loss = criterion(model(x), y)
                loss.backward()
                opt.step()
                total += loss.item() * x.size(0)
            if sched:
                sched.step()
            tr = total / len(tl.dataset)
            v_loss, p, l, _ = run_eval(model, vl, criterion)
            f1 = f1_score(l, p, average="macro")
            history.append({"phase": phase, "epoch": e, "train_loss": tr, "val_loss": v_loss,
                            "val_acc": accuracy_score(l, p), "val_macro_f1": f1})
            if f1 > best:
                best = f1
                torch.save(model.state_dict(), out_path)
            print(f"{args.model} {phase} {e:2d} | train {tr:.3f} | val loss {v_loss:.3f} | "
                  f"acc {accuracy_score(l, p):.3f} | macro-F1 {f1:.3f} | {time.time() - t0:.0f}s")

    if args.model == "baseline":
        run_phase(args.epochs, model.parameters(), 1e-3, "finetune")
    else:
        for p_ in model.parameters():
            p_.requires_grad = False
        for p_ in head.parameters():
            p_.requires_grad = True
        run_phase(args.head_epochs, head.parameters(), 1e-3, "head")
        for p_ in model.parameters():
            p_.requires_grad = True
        run_phase(args.epochs, model.parameters(), 1e-4, "finetune")

    json.dump(history, open(f"{args.model}_history.json", "w"), indent=1)
    print(f"\nBest val macro-F1 {best:.3f}; weights saved to {out_path}")


def eval_cmd(args):
    seed_everything()
    _, _, test_df = load_splits(args.data)
    model = load_trained(args.model, args.weights)
    loader = make_loader(test_df, EVAL_TF, args.batch, False, args.workers)
    _, preds, labels, probs = run_eval(model, loader)
    res = report(labels, preds, probs, f"{args.model} (test set)")
    save_confusion(labels, preds, f"{args.model} confusion matrix", f"{args.model}_cm.png")
    json.dump(res, open(f"{args.model}_test_results.json", "w"), indent=1)


def svm_cmd(args):
    """Classical ML baseline: colour histogram + downsampled grey pixels -> RBF SVM."""
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    train_df, _, test_df = load_splits(args.data)
    if len(train_df) > args.max_train:
        train_df = train_df.sample(args.max_train, random_state=0)

    def feats(path):
        im = Image.open(path).convert("RGB").resize((64, 64))
        hsv = np.array(im.convert("HSV"))
        hist = np.concatenate([np.histogram(hsv[..., c], bins=16, range=(0, 255))[0] for c in range(3)]).astype(float)
        hist /= hist.sum() + 1e-8
        grey = np.array(im.convert("L").resize((16, 16)), dtype=float).ravel() / 255.0
        return np.concatenate([hist, grey])

    print("Extracting features ...")
    Xtr = np.array([feats(p) for p in train_df["path"]])
    Xte = np.array([feats(p) for p in test_df["path"]])
    svm = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10, class_weight="balanced"))
    svm.fit(Xtr, train_df["label"].values)
    pred = svm.predict(Xte)
    report(test_df["label"].values, pred, np.eye(len(CLASSES))[pred], "SVM (colour histogram + pixels)")


# --------------------------------------------------------------------------- Grad-CAM
class GradCAM:
    def __init__(self, model, layer):
        self.model = model.eval()
        self.acts = self.grads = None
        layer.register_forward_hook(self._fwd)

    def _fwd(self, module, inp, out):
        self.acts = out.detach()
        if out.requires_grad:
            out.register_hook(lambda g: setattr(self, "grads", g.detach()))

    def __call__(self, x, class_idx=None):
        self.model.zero_grad()
        with torch.enable_grad():
            out = self.model(x)
            probs = torch.softmax(out, 1)[0]
            idx = out.argmax(1).item() if class_idx is None else class_idx
            out[0, idx].backward()
        w = self.grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * self.acts).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)[0, 0]
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam.cpu().numpy(), idx, probs.detach().cpu().numpy()


def overlay(pil_img, cam):
    img = np.array(pil_img.convert("RGB").resize((IMG_SIZE, IMG_SIZE)))
    heat = (matplotlib.colormaps["jet"](cam)[..., :3] * 255).astype(np.uint8)
    return (0.55 * img + 0.45 * heat).astype(np.uint8)


def gradcam_cmd(args):
    model = load_trained(args.model, args.weights)
    engine = GradCAM(model, target_layer(args.model, model))
    pil = Image.open(args.image).convert("RGB")
    x = EVAL_TF(pil).unsqueeze(0).to(DEVICE)
    cam, idx, probs = engine(x)
    fig, ax = plt.subplots(1, 2, figsize=(8, 4))
    ax[0].imshow(pil.resize((IMG_SIZE, IMG_SIZE)))
    ax[0].set_title("Input")
    ax[1].imshow(overlay(pil, cam))
    ax[1].set_title(f"Grad-CAM: {CLASSES[idx]} ({probs[idx]:.0%})")
    for a in ax:
        a.axis("off")
    plt.tight_layout()
    plt.savefig("gradcam_output.png", dpi=150)
    print("Saved gradcam_output.png | prediction:", CLASSES[idx], f"{probs[idx]:.2%}")


# --------------------------------------------------------------------------- RAG knowledge base
SRC = "Summarised from public patient information (DermNet NZ / AAD / NHS) - verify before citing"
KB = [
    {"class_code": "akiec", "section": "appearance", "source": SRC, "text": "Actinic keratosis typically appears as rough, dry, scaly patches on sun-exposed skin such as the face, scalp, ears and hands. Bowen's disease is a persistent, well-defined red scaly patch that can look like eczema but does not clear up."},
    {"class_code": "akiec", "section": "risk", "source": SRC, "text": "These lesions are considered pre-cancerous or very early (in situ) skin cancer. A small proportion can progress to invasive squamous cell carcinoma, so they should not be ignored."},
    {"class_code": "akiec", "section": "next_steps", "source": SRC, "text": "A doctor or dermatologist should examine the lesion. Treatment options include freezing, medicated creams, or minor procedures, and sun protection helps prevent new lesions."},
    {"class_code": "bcc", "section": "appearance", "source": SRC, "text": "Basal cell carcinoma often looks like a pearly or waxy bump, sometimes with tiny visible blood vessels, or a sore that bleeds, crusts and does not heal. It most often occurs on sun-exposed areas."},
    {"class_code": "bcc", "section": "risk", "source": SRC, "text": "It is the most common type of skin cancer. It grows slowly and rarely spreads to other parts of the body, but it can damage surrounding tissue if left untreated."},
    {"class_code": "bcc", "section": "next_steps", "source": SRC, "text": "Medical assessment is needed. Treatment is commonly surgical removal, and other options exist depending on size and location. Early treatment gives very good outcomes."},
    {"class_code": "bkl", "section": "appearance", "source": SRC, "text": "Benign keratosis-like lesions include seborrheic keratoses and sun-related age spots. They often look waxy, rough or 'stuck on' to the skin and range from light tan to dark brown."},
    {"class_code": "bkl", "section": "risk", "source": SRC, "text": "These lesions are harmless and do not turn into cancer, but some can resemble melanoma, which is why a changing or unusual one should be checked."},
    {"class_code": "bkl", "section": "next_steps", "source": SRC, "text": "No treatment is needed unless the lesion is irritated or bothersome. See a doctor if it bleeds, changes quickly, or you are unsure what it is."},
    {"class_code": "df", "section": "appearance", "source": SRC, "text": "Dermatofibroma is a small, firm, raised nodule, often pink to brown, most commonly on the legs. It may dimple inward when pinched from the sides."},
    {"class_code": "df", "section": "risk", "source": SRC, "text": "It is a benign growth of fibrous tissue and is not cancerous. It is usually harmless and stable over time."},
    {"class_code": "df", "section": "next_steps", "source": SRC, "text": "Treatment is usually unnecessary. See a doctor if it grows quickly, changes appearance, becomes painful, or if the diagnosis is uncertain."},
    {"class_code": "mel", "section": "appearance", "source": SRC, "text": "Melanoma may appear as a new dark spot or a change in an existing mole. Warning signs include asymmetry, irregular borders, uneven colour, a large diameter, and evolution (changes in size, shape or colour)."},
    {"class_code": "mel", "section": "risk", "source": SRC, "text": "Melanoma is the most serious type of skin cancer because it can spread to other organs. Detecting and removing it early greatly improves the chances of a good outcome."},
    {"class_code": "mel", "section": "next_steps", "source": SRC, "text": "Any lesion suspected to be melanoma should be assessed promptly by a doctor or dermatologist. Diagnosis is confirmed by examining a sample of the lesion under a microscope."},
    {"class_code": "nv", "section": "appearance", "source": SRC, "text": "A common mole (melanocytic nevus) is usually a round or oval spot with an even colour and a smooth, well-defined border, and it tends to stay the same over time."},
    {"class_code": "nv", "section": "risk", "source": SRC, "text": "Most moles are benign. Having many moles is a risk factor for melanoma, so changes in an existing mole are worth noticing."},
    {"class_code": "nv", "section": "next_steps", "source": SRC, "text": "Check moles regularly. See a doctor if a mole changes in size, shape or colour, becomes itchy, bleeds, or looks different from your other moles."},
    {"class_code": "vasc", "section": "appearance", "source": SRC, "text": "Vascular lesions such as cherry angiomas appear as red, purple or blue spots or bumps caused by clusters of small blood vessels. Pyogenic granulomas are red, fast-growing bumps that bleed easily."},
    {"class_code": "vasc", "section": "risk", "source": SRC, "text": "Most vascular lesions are benign and harmless, although some, such as pyogenic granulomas, can bleed repeatedly."},
    {"class_code": "vasc", "section": "next_steps", "source": SRC, "text": "Treatment is usually optional. See a doctor if the lesion bleeds, grows quickly, or looks unusual, so other conditions can be ruled out."},
]


class KnowledgeBase:
    """Tiny retrieval index: TF-IDF similarity + metadata filter on the predicted class."""

    def __init__(self, docs):
        self.docs = docs
        self.vec = TfidfVectorizer(stop_words="english").fit([d["text"] for d in docs])
        self.mat = self.vec.transform([d["text"] for d in docs])

    def retrieve(self, class_code, query, k=3):
        idx = [i for i, d in enumerate(self.docs) if d["class_code"] == class_code]
        sims = (self.mat[idx] @ self.vec.transform([query]).T).toarray().ravel()
        order = np.argsort(-sims, kind="stable")[:k]
        return [self.docs[idx[i]] for i in order]


def llm_rewrite(pred_text, passages):
    """Optional: rephrase retrieved text with Claude. Needs ANTHROPIC_API_KEY. Returns None on any failure."""
    try:
        import anthropic
        client = anthropic.Anthropic()
        ctx = "\n".join(f"[{i + 1}] {p['text']}" for i, p in enumerate(passages))
        prompt = ("You explain the output of a skin lesion classifier to a student. Use ONLY the numbered context, "
                  "cite passages like [1], do not diagnose, and say so if the context lacks something. "
                  f"Under 150 words.\n\nModel output: {pred_text}\n\nContext:\n{ctx}")
        r = client.messages.create(model="claude-sonnet-5-5", max_tokens=500,
                                   messages=[{"role": "user", "content": prompt}])
        return r.content[0].text
    except Exception:
        return None


def explain(probs, kb, use_llm=False):
    order = np.argsort(-probs)
    top, second = CLASSES[order[0]], CLASSES[order[1]]
    p_top, p_second = float(probs[order[0]]), float(probs[order[1]])
    main = kb.retrieve(top, f"what does {top} look like, how serious is it, what should I do", k=3)
    alt = kb.retrieve(second, "how serious is it", k=1)
    pred_text = f"{FULL_NAMES[top]} ({p_top:.0%}); second most likely: {FULL_NAMES[second]} ({p_second:.0%})"
    if use_llm:
        text = llm_rewrite(pred_text, main + alt)
        if text:
            return "**About this result**\n\n" + text
    out = f"**About {FULL_NAMES[top]}**\n\n" + "\n\n".join(f"- {d['text']}  \n  *(source: {d['source']})*" for d in main)
    if p_second > 0.15:
        out += (f"\n\n**Also considered by the model ({p_second:.0%}): {FULL_NAMES[second]}**\n\n"
                f"- {alt[0]['text']}  \n  *(source: {alt[0]['source']})*")
    return out


# --------------------------------------------------------------------------- Gradio app
def app_cmd(args):
    import gradio as gr
    model = load_trained(args.model, args.weights)
    engine = GradCAM(model, target_layer(args.model, model))
    kb = KnowledgeBase(KB)

    def predict(img):
        if img is None:
            return None, None, "Please upload an image.", ""
        pil = Image.fromarray(img).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
        x = EVAL_TF(pil).unsqueeze(0).to(DEVICE)
        cam, idx, probs = engine(x)
        scores = {f"{c} - {FULL_NAMES[c]}": float(probs[i]) for i, c in enumerate(CLASSES)}
        top, p = CLASSES[idx], float(probs[idx])
        msg = f"**Top prediction:** {FULL_NAMES[top]} ({p:.0%} confidence)\n\n"
        if top in HIGH_RISK or p < CONF_THRESHOLD:          # safety rule is hard-coded, not left to any LLM
            msg += ("⚠️ **Please consult a dermatologist for evaluation.** This is a higher-risk category "
                    "or the model is not confident.\n\n")
        msg += "*Educational tool only. This is not a medical diagnosis.*"
        return overlay(pil, cam), scores, msg, explain(probs, kb, args.llm)

    demo = gr.Interface(
        fn=predict,
        inputs=gr.Image(label="Upload a dermoscopic skin lesion image"),
        outputs=[gr.Image(label="Grad-CAM: where the model looked"),
                 gr.Label(num_top_classes=7, label="Class probabilities"),
                 gr.Markdown(label="Result"),
                 gr.Markdown(label="Explanation (retrieved from knowledge base)")],
        title="DermaScan-AI",
        description=f"Explainable skin lesion classification ({args.model} + Grad-CAM + retrieval-grounded "
                    "explanations). Trained on HAM10000. Educational use only - not medical advice.")
    demo.launch(share=args.share)


# --------------------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser(description="DermaScan-AI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, weights=False, data=False):
        p.add_argument("--model", default="efficientnet_b0", choices=["efficientnet_b0", "resnet50", "baseline"])
        if weights:
            p.add_argument("--weights", default="efficientnet_b0_best.pt")
        if data:
            p.add_argument("--data", default="data")
            p.add_argument("--batch", type=int, default=32)
            p.add_argument("--workers", type=int, default=0)

    p = sub.add_parser("app")
    common(p, weights=True)
    p.add_argument("--share", action="store_true", help="create a temporary public link")
    p.add_argument("--llm", action="store_true", help="rephrase explanation with Claude (needs ANTHROPIC_API_KEY)")
    p.set_defaults(fn=app_cmd)

    p = sub.add_parser("eval")
    common(p, weights=True, data=True)
    p.set_defaults(fn=eval_cmd)

    p = sub.add_parser("train")
    common(p, data=True)
    p.add_argument("--head-epochs", type=int, default=3)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--max-train", type=int, default=0, help="use only N training images (quick demo)")
    p.add_argument("--out", default=None)
    p.set_defaults(fn=train_cmd)

    p = sub.add_parser("baseline")
    common(p, data=True)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--max-train", type=int, default=0)
    p.add_argument("--head-epochs", type=int, default=0)
    p.add_argument("--out", default=None)
    p.set_defaults(fn=lambda a: (setattr(a, "model", "baseline"), train_cmd(a)))

    p = sub.add_parser("svm")
    common(p, data=True)
    p.add_argument("--max-train", type=int, default=3000)
    p.set_defaults(fn=svm_cmd)

    p = sub.add_parser("gradcam")
    common(p, weights=True)
    p.add_argument("--image", required=True)
    p.set_defaults(fn=gradcam_cmd)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
