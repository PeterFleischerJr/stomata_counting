
#!/usr/bin/env python3
import argparse, glob, os
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from stomata_core import gray_to_pil, draw_cross_on_pil, compute_area_mm2
from stomata_nn_core import load_gray_scaled, build_model, predict_stomata_map, extract_peaks

def pick_device(choice: str):
    if choice == "cpu": return "cpu"
    if choice == "cuda": return "cuda" if torch.cuda.is_available() else "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"  # auto

def main():
    ap = argparse.ArgumentParser(description="Run NN inference (rectangles, 2-class).")
    ap.add_argument("--model", required=True)
    ap.add_argument("--pattern", required=True)
    ap.add_argument("--out-dir", default="./nn_out")
    ap.add_argument("--scale", type=float, default=None)
    ap.add_argument("--heat-thresh", type=float, default=0.45)
    ap.add_argument("--min-dist", type=int, default=6)
    ap.add_argument("--cross-len", type=int, default=10)
    ap.add_argument("--um-per-pixel", type=float, default=0.0)
    ap.add_argument("--device", choices=["auto","cpu","cuda"], default="auto")
    ap.add_argument("--base", type=int, default=None)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    overlay_dir = os.path.join(args.out_dir, "overlays_nn"); os.makedirs(overlay_dir, exist_ok=True)

    ckpt = torch.load(args.model, map_location="cpu")
    meta = ckpt.get("meta", {})
    scale = args.scale if args.scale is not None else meta.get("scale", 0.5)
    base  = args.base if args.base is not None else meta.get("base", 8)
    device = pick_device(args.device)

    model = build_model(base=base, num_classes=2)
    model.load_state_dict(ckpt["model"])
    model.to(device)

    rows = []
    for path in tqdm(sorted(glob.glob(args.pattern))):
        name = os.path.basename(path)
        g = load_gray_scaled(path, scale)
        heat = predict_stomata_map(model, g, device=device)
        pts = extract_peaks(heat, threshold=args.heat_thresh, min_distance=args.min_dist)
        pil = gray_to_pil(g)
        for (x,y) in pts:
            draw_cross_on_pil(pil, x, y, L=args.cross_len, color=(200,0,200), width=2)
        out_png = os.path.join(overlay_dir, name.replace(".jpg","_nn.png").replace(".png","_nn.png"))
        pil.save(out_png)

        area_mm2 = compute_area_mm2(g.shape, scale, args.um_per_pixel) if args.um_per_pixel>0 else 0.0
        density = (len(pts)/area_mm2) if area_mm2>0 else ""

        rows.append({"image": name, "nn_count": len(pts),
                     "area_mm2": round(area_mm2,6) if area_mm2>0 else "",
                     "density_stomata_per_mm2": round(density,2) if area_mm2>0 else "",
                     "overlay_nn": out_png})

    df = pd.DataFrame(rows)
    csv_path = os.path.join(args.out_dir, "stomata_nn_predictions.csv")
    df.to_csv(csv_path, index=False)
    print("Saved:", csv_path)

    import zipfile
    zip_path = os.path.join(args.out_dir, "overlays_nn.zip")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for r in rows:
            zf.write(r["overlay_nn"], arcname=os.path.basename(r["overlay_nn"]))
    print("Overlays ZIP:", zip_path)

if __name__ == "__main__":
    main()
