
#!/usr/bin/env python3
import argparse, glob, os, random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split, Subset
from tqdm import tqdm
from stomata_nn_core import StomataRects2C, build_model

def set_seed(s=42):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

def pick_device(choice: str):
    if choice == "cpu": return "cpu"
    if choice == "cuda": return "cuda" if torch.cuda.is_available() else "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"  # auto

def main():
    ap = argparse.ArgumentParser(description="Train 2-class stomata model (rectangle POS/NEG).")
    ap.add_argument("--pattern", required=True)
    ap.add_argument("--manual-dir", required=True)
    ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--target-size", type=int, default=768)
    ap.add_argument("--resize-mode", choices=["pad","resize"], default="pad")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val-ratio", type=float, default=0.2)
    ap.add_argument("--model-out", default="./stomata_nn_model_rects.pth")
    ap.add_argument("--augment", action="store_true")
    ap.add_argument("--device", choices=["auto","cpu","cuda"], default="auto")
    ap.add_argument("--base", type=int, default=8)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--pos-weight", type=float, default=5.0)
    ap.add_argument("--neg-weight", type=float, default=5.0)
    ap.add_argument("--fallback-box", type=int, default=6, help="Half-size for point CSV fallback")
    args = ap.parse_args()

    set_seed(123)
    device = pick_device(args.device)
    print("Device:", device)

    images = sorted(glob.glob(args.pattern))
    if not images: raise SystemExit(f"No files for pattern: {args.pattern}")

    ds = StomataRects2C(images, manual_dir=args.manual_dir, scale=args.scale,
                        target_size=args.target_size, resize_mode=args.resize_mode,
                        pos_weight=args.pos_weight, neg_weight=args.neg_weight,
                        fallback_box=args.fallback_box, augment=args.augment)
    N = len(ds); print(f"Dataset size: {N}")
    if args.val_ratio <= 0.0 or N < 3:
        train_ds, val_ds = ds, Subset(ds, [])
    else:
        n_val = max(1, min(N-1, int(N*args.val_ratio)))
        n_train = N - n_val
        train_ds, val_ds = random_split(ds, [n_train, n_val], generator=torch.Generator().manual_seed(42))

    bs = min(args.batch_size, len(train_ds)) if len(train_ds)>0 else 1
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=0)
    val_loader = None if len(val_ds)==0 else DataLoader(val_ds, batch_size=min(bs, len(val_ds)), shuffle=False, num_workers=0)

    model = build_model(base=args.base, num_classes=2).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss(reduction="none")
    scaler = torch.cuda.amp.GradScaler(enabled=(device=="cuda" and args.amp))

    log_rows = []
    best_val = 1e9
    for epoch in range(1, args.epochs+1):
        model.train(); tr_loss = 0.0
        for img, tgt, wgt, _ in tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs} - train"):
            img, tgt, wgt = img.to(device), tgt.to(device), wgt.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=(device=="cuda" and args.amp)):
                logits = model(img)                 # [B,2,H,W]
                loss_map = criterion(logits, tgt)   # [B,H,W]
                loss = (loss_map * wgt).mean()
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
            tr_loss += loss.item() * img.size(0)
        tr_loss /= max(1, len(train_loader.dataset))

        va_loss = None
        if val_loader is not None:
            model.eval(); vl = 0.0
            with torch.no_grad():
                for img, tgt, wgt, _ in tqdm(val_loader, desc=f"Epoch {epoch}/{args.epochs} - val"):
                    img, tgt, wgt = img.to(device), tgt.to(device), wgt.to(device)
                    with torch.cuda.amp.autocast(enabled=(device=="cuda" and args.amp)):
                        logits = model(img)
                        loss_map = criterion(logits, tgt)
                        loss = (loss_map * wgt).mean()
                    vl += loss.item() * img.size(0)
            va_loss = vl / max(1, len(val_loader.dataset))
            print(f"Epoch {epoch}: train={tr_loss:.4f} val={va_loss:.4f}")
            if va_loss < best_val:
                best_val = va_loss
                torch.save({"model": model.state_dict(),
                            "meta": {"scale": args.scale, "target_size": args.target_size,
                                     "resize_mode": args.resize_mode, "base": args.base}},
                           args.model_out)
                print("Saved best model to", args.model_out)
        else:
            print(f"Epoch {epoch}: train={tr_loss:.4f} (no val)")
            torch.save({"model": model.state_dict(),
                        "meta": {"scale": args.scale, "target_size": args.target_size,
                                 "resize_mode": args.resize_mode, "base": args.base}},
                       args.model_out)

        log_rows.append({"epoch": epoch, "train_loss": tr_loss, "val_loss": (va_loss if va_loss is not None else "")})

    pd.DataFrame(log_rows).to_csv(os.path.splitext(args.model_out)[0]+"_log.csv", index=False)
    print("Training finished.")

if __name__ == "__main__": main()
