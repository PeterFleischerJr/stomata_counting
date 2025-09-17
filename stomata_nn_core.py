
import os, random
from typing import List, Tuple, Dict
import numpy as np
import pandas as pd
from skimage import io, color
from skimage.transform import rescale, resize
import torch
import torch.nn as nn

def load_gray_scaled(path: str, scale: float):
    img = io.imread(path)
    if img.ndim == 3:
        g = color.rgb2gray(img)
    else:
        g = img.astype(np.float32) / 255.0
    if scale != 1.0:
        g = rescale(g, scale, anti_aliasing=True)
    g = (g - g.min()) / (g.max() - g.min() + 1e-8)
    return g.astype(np.float32)

def resize_and_pad_rects(g: np.ndarray, rects: List[Tuple[float,float,float,float]], target_hw=(768,768), mode='pad'):
    th, tw = target_hw
    h, w = g.shape
    if mode == 'resize':
        sx, sy = tw / w, th / h
        g2 = resize(g, (th, tw), preserve_range=True, anti_aliasing=True).astype(np.float32)
        rects2 = [(x0*sx, y0*sy, x1*sx, y1*sy) for (x0,y0,x1,y1) in rects]
        s = (sx + sy)/2.0
        return g2, rects2, s
    s = min(tw / w, th / h)
    nh, nw = int(round(h * s)), int(round(w * s))
    g2 = resize(g, (nh, nw), preserve_range=True, anti_aliasing=True).astype(np.float32)
    pad_t = (th - nh) // 2
    pad_b = th - nh - pad_t
    pad_l = (tw - nw) // 2
    pad_r = tw - nw - pad_l
    g_pad = np.pad(g2, ((pad_t,pad_b),(pad_l,pad_r)), mode='constant', constant_values=0)
    rects2 = [(x0*s + pad_l, y0*s + pad_t, x1*s + pad_l, y1*s + pad_t) for (x0,y0,x1,y1) in rects]
    return g_pad, rects2, s

def _augment_rects(g: np.ndarray, pos, neg):
    h, w = g.shape
    def flip_lr_rects(rects):
        return [(w-1-x1, y0, w-1-x0, y1) for (x0,y0,x1,y1) in rects]
    def flip_ud_rects(rects):
        return [(x0, h-1-y1, x1, h-1-y0) for (x0,y0,x1,y1) in rects]
    def rot90_rects(rects, hw):
        H, W = hw
        out = []
        for (x0,y0,x1,y1) in rects:
            x0n,y0n = y0, H-1-x0
            x1n,y1n = y1, H-1-x1
            x0n,x1n = min(x0n,x1n), max(x0n,x1n)
            y0n,y1n = min(y0n,y1n), max(y0n,y1n)
            out.append((x0n,y0n,x1n,y1n))
        return out
    import numpy as np
    import random
    if random.random() < 0.5:
        g = np.fliplr(g).copy()
        pos = flip_lr_rects(pos); neg = flip_lr_rects(neg)
    if random.random() < 0.5:
        g = np.flipud(g).copy()
        pos = flip_ud_rects(pos); neg = flip_ud_rects(neg)
    k = random.choice([0,1,2,3])
    for _ in range(k):
        g = np.rot90(g).copy()
        pos = rot90_rects(pos, g.shape)
        neg = rot90_rects(neg, g.shape)
    g = np.clip(g * (0.9 + 0.2*random.random()) + (random.random()*0.05), 0, 1)
    return g, pos, neg

def paint_rect(arr: np.ndarray, rect, value, op="set"):
    (x0,y0,x1,y1) = rect
    x0, y0, x1, y1 = int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1))
    if x0>x1: x0,x1=x1,x0
    if y0>y1: y0,y1=y1,y0
    x0 = max(0, min(arr.shape[1], x0))
    x1 = max(0, min(arr.shape[1], x1))
    y0 = max(0, min(arr.shape[0], y0))
    y1 = max(0, min(arr.shape[0], y1))
    if x0>=x1 or y0>=y1: return
    if op=="set":
        arr[y0:y1, x0:x1] = value
    elif op=="mul":
        arr[y0:y1, x0:x1] *= value
    elif op=="max":
        arr[y0:y1, x0:x1] = np.maximum(arr[y0:y1, x0:x1], value)

class StomataRects2C(torch.utils.data.Dataset):
    def __init__(self, image_paths: List[str], manual_dir: str, scale: float=0.5,
                 target_size: int=768, resize_mode: str='pad',
                 pos_weight: float=5.0, neg_weight: float=5.0,
                 fallback_box: int=6, augment: bool=True):
        self.image_paths = list(image_paths)
        self.manual_dir = manual_dir
        self.scale = scale
        self.target_hw = (target_size, target_size) if isinstance(target_size, int) else tuple(target_size)
        self.resize_mode = resize_mode
        self.pos_weight = float(pos_weight)
        self.neg_weight = float(neg_weight)
        self.fallback_box = int(fallback_box)
        self.augment = augment

        self.pos_rects = {}
        self.neg_rects = {}
        for p in self.image_paths:
            name = os.path.basename(p)
            base, _ = os.path.splitext(name)
            csv_path = os.path.join(self.manual_dir, f"{base}_manual.csv")
            pos, neg = [], []
            if os.path.exists(csv_path):
                import pandas as pd
                try:
                    df = pd.read_csv(csv_path)
                    if {"x0","y0","x1","y1","label"}.issubset(df.columns):
                        for x0,y0,x1,y1,l in zip(df["x0"],df["y0"],df["x1"],df["y1"],df["label"]):
                            ((pos) if int(l)==1 else (neg)).append((float(x0),float(y0),float(x1),float(y1)))
                    elif {"x","y","label"}.issubset(df.columns):
                        for x,y,l in zip(df["x"],df["y"],df["label"]):
                            x0,y0 = float(x)-self.fallback_box, float(y)-self.fallback_box
                            x1,y1 = float(x)+self.fallback_box, float(y)+self.fallback_box
                            ((pos) if int(l)==1 else (neg)).append((x0,y0,x1,y1))
                    elif {"x","y"}.issubset(df.columns):
                        for x,y in zip(df["x"],df["y"]):
                            x0,y0 = float(x)-self.fallback_box, float(y)-self.fallback_box
                            x1,y1 = float(x)+self.fallback_box, float(y)+self.fallback_box
                            pos.append((x0,y0,x1,y1))
                except Exception:
                    pass
            self.pos_rects[name] = pos
            self.neg_rects[name] = neg

        self.index = [p for p in self.image_paths if len(self.pos_rects.get(os.path.basename(p), []))>0]
        if len(self.index) == 0:
            raise RuntimeError("No labeled images found (need at least one POS rectangle).")

    def __len__(self): return len(self.index)

    def __getitem__(self, i):
        path = self.index[i]
        name = os.path.basename(path)
        g = load_gray_scaled(path, self.scale)
        pos = list(self.pos_rects.get(name, []))
        neg = list(self.neg_rects.get(name, []))

        if self.augment:
            g, pos, neg = _augment_rects(g, pos, neg)

        g2, pos2, _ = resize_and_pad_rects(g, pos, self.target_hw, self.resize_mode)
        _,  neg2, _ = resize_and_pad_rects(g, neg, self.target_hw, self.resize_mode)

        import numpy as np, torch
        H, W = self.target_hw
        target = np.zeros((H, W), dtype=np.int64)
        weight = np.ones((H, W), dtype=np.float32)

        for r in pos2:
            paint_rect(target, r, 1, op="set")
            paint_rect(weight, r, self.pos_weight, op="mul")
        for r in neg2:
            paint_rect(weight, r, self.neg_weight, op="mul")

        img = torch.from_numpy(g2)[None, ...].float()
        tgt = torch.from_numpy(target)
        wgt = torch.from_numpy(weight).float()
        return img, tgt, wgt, name

import torch.nn as nn, numpy as np, torch

class ConvBNReLU(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, s=1, p=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, k, s, p, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
    def forward(self, x): return self.block(x)

class SmallUNet(nn.Module):
    def __init__(self, base=8, num_classes=2):
        super().__init__()
        self.d1 = nn.Sequential(ConvBNReLU(1, base), ConvBNReLU(base, base))
        self.p1 = nn.MaxPool2d(2)
        self.d2 = nn.Sequential(ConvBNReLU(base, base*2), ConvBNReLU(base*2, base*2))
        self.p2 = nn.MaxPool2d(2)
        self.d3 = nn.Sequential(ConvBNReLU(base*2, base*4), ConvBNReLU(base*4, base*4))
        self.u2 = nn.ConvTranspose2d(base*4, base*2, 2, stride=2)
        self.u2b = nn.Sequential(ConvBNReLU(base*4, base*2), ConvBNReLU(base*2, base*2))
        self.u1 = nn.ConvTranspose2d(base*2, base, 2, stride=2)
        self.u1b = nn.Sequential(ConvBNReLU(base*2, base), ConvBNReLU(base, base))
        self.head = nn.Conv2d(base, num_classes, kernel_size=1)
    def forward(self, x):
        d1 = self.d1(x); p1 = self.p1(d1)
        d2 = self.d2(p1); p2 = self.p2(d2)
        d3 = self.d3(p2)
        u2 = self.u2(d3); u2 = torch.cat([u2, d2], dim=1); u2 = self.u2b(u2)
        u1 = self.u1(u2); u1 = torch.cat([u1, d1], dim=1); u1 = self.u1b(u1)
        logits = self.head(u1)
        return logits

def build_model(base=8, num_classes=2):
    return SmallUNet(base=base, num_classes=num_classes)

def _pad_to_multiple(arr, m=4):
    H, W = arr.shape
    ph = (m - (H % m)) % m
    pw = (m - (W % m)) % m
    if ph==0 and pw==0:
        return arr, (0,0,0,0)
    out = np.pad(arr, ((0,ph),(0,pw)), mode='constant')
    return out, (0,0,ph,pw)

def predict_stomata_map(model, img, device="cpu", tile=768, overlap=64):
    model.eval()
    H, W = img.shape
    out = np.zeros((H, W), dtype=np.float32)
    with torch.no_grad():
        for y0 in range(0, H, max(1,tile-overlap)):
            for x0 in range(0, W, max(1,tile-overlap)):
                y1 = min(y0+tile, H); x1 = min(x0+tile, W)
                patch = img[y0:y1, x0:x1]
                patch_p, (a,b,ph,pw) = _pad_to_multiple(patch, 4)
                tens = torch.from_numpy(patch_p)[None, None, ...].to(device)
                logits = model(tens)
                prob = torch.softmax(logits, dim=1)[0,1].cpu().numpy().astype(np.float32)
                if ph or pw:
                    prob = prob[:patch.shape[0], :patch.shape[1]]
                out[y0:y1, x0:x1] = np.maximum(out[y0:y1, x0:x1], prob)
    return out

def extract_peaks(heat: np.ndarray, threshold: float=0.5, min_distance: int=6):
    from skimage.feature import peak_local_max
    coords = peak_local_max(heat, threshold_abs=threshold, min_distance=min_distance, exclude_border=False)
    pts = [(float(x), float(y)) for (y,x) in coords]
    return pts
