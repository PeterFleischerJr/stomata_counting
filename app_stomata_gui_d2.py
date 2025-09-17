
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

Stomata GUI (with Detectron2 integration) – Debug build
- Manual labeling (POS/NEG rectangles)
- Morphological auto-detect
- UNet train/apply
- Detectron2 apply (and optional COCO converter if present)
This build adds verbose [INFO] prints so you can trace startup and actions.

import os, sys, subprocess, threading, math, json
import tkinter as tk
from tkinter import filedialog, messagebox
import pandas as pd
from PIL import Image, ImageTk

# Local modules (must be present alongside this app)
from stomata_core import (
    DetectionParams, load_gray, auto_detect, save_all_red, gray_to_pil,
    compute_area_mm2, draw_cross_on_pil
)
from stomata_nn_core import (
    load_gray_scaled, build_model, predict_stomata_map, extract_peaks
)

import torch

HELP_TEXT = (
    "Drag LMB: add POS (green rect) | Drag RMB: add NEG (red rect)\n"
    "Click LMB on POS / RMB on NEG: delete with confirm\n"
    "Shift+LMB / Shift+RMB: delete nearest POS/NEG (no confirm)\n"
    "Ctrl+Z / Ctrl+Y: Undo / Redo"
)

ORANGE = (255,165,0)

def _print_cmd(cmd):
    try:
        print("[CMD] ", " ".join(cmd))
    except Exception:
        print("[CMD] ", cmd)

class StomataGUI(tk.Tk):
    def __init__(self):
        print("[INFO] Initializing GUI components…")
        super().__init__()
        self.title("Stomata Counter – UNet + Detectron2 [DEBUG]")
        self.geometry("1400x980")

        # Default params
        print("[INFO] Setting default parameters…")
        self.params = DetectionParams()
        self.images = []
        self.i = 0
        self.auto_points = {}
        self.nn_points = {}
        self.nn_heat = {}
        self.d2_boxes = {}     # {name: [(x0,y0,x1,y1,cls,score), ...]}
        self.manual_pos = {}
        self.manual_neg = {}

        # Variables (morph / display)
        self.scale_var = tk.DoubleVar(value=self.params.scale)
        self.disk_var = tk.IntVar(value=self.params.disk_radius)
        self.min_area_var = tk.IntVar(value=self.params.min_area)
        self.max_area_var = tk.IntVar(value=self.params.max_area)
        self.aspect_var = tk.DoubleVar(value=self.params.aspect_min)
        self.ecc_var = tk.DoubleVar(value=self.params.ecc_min)
        self.close_var = tk.IntVar(value=self.params.close_radius)
        self.cross_var = tk.IntVar(value=self.params.cross_len)
        self.umpix_var = tk.DoubleVar(value=0.0)

        # Visibility toggles
        self.show_auto = tk.BooleanVar(value=True)
        self.show_nn   = tk.BooleanVar(value=True)
        self.show_pos  = tk.BooleanVar(value=True)
        self.show_neg  = tk.BooleanVar(value=True)
        self.show_d2   = tk.BooleanVar(value=True)

        # NN vars
        self.target_size_var = tk.IntVar(value=768)
        self.val_ratio_var = tk.DoubleVar(value=0.2)
        self.batch_size_var = tk.IntVar(value=1)
        self.base_var = tk.IntVar(value=8)
        self.device_var = tk.StringVar(value="auto")
        self.amp_var = tk.BooleanVar(value=True)
        self.nn_thresh_var = tk.DoubleVar(value=0.55)
        self.nn_mindist_var = tk.IntVar(value=8)

        # D2 vars
        self.d2_thresh_var = tk.DoubleVar(value=0.5)
        self.d2_classes_var = tk.StringVar(value="stoma")  # comma-separated names

        # Output
        self.out_dir = tk.StringVar(value=os.path.abspath("./out_gui"))
        os.makedirs(self.out_dir.get(), exist_ok=True)

        self.undo_stack = []
        self.redo_stack = []

        print("[INFO] Calling _build_ui()…")
        self._build_ui()
        print("[INFO] Finished GUI initialization.")

        # Canvas state
        self.canvas_img = None
        self.drag_start = None
        self.drag_label = None
        self.temp_rect_item = None

        # Bindings
        self.bind_all("<Key-s>", self.on_save_key)
        self.bind_all("<Key-n>", lambda e: self.next_image())
        self.bind_all("<Key-p>", lambda e: self.prev_image())
        self.bind_all("<Control-z>", lambda e: self.undo())
        self.bind_all("<Control-y>", lambda e: self.redo())

    def _build_ui(self):
        print("[INFO] Building UI layout…")
        # Top bar
        top = tk.Frame(self); top.pack(side=tk.TOP, fill=tk.X)
        tk.Button(top, text="Open Images…", command=self.open_images).pack(side=tk.LEFT, padx=5, pady=5)
        tk.Button(top, text="Prev [P]", command=self.prev_image).pack(side=tk.LEFT, padx=2)
        tk.Button(top, text="Next [N]", command=self.next_image).pack(side=tk.LEFT, padx=2)
        tk.Button(top, text="Auto Detect (morph)", command=self.auto_detect_current).pack(side=tk.LEFT, padx=10)
        tk.Button(top, text="Save [S]", command=self.save_current).pack(side=tk.LEFT, padx=2)
        tk.Button(top, text="Export FINAL CSV + Overlays", command=self.export_final).pack(side=tk.LEFT, padx=10)
        tk.Label(top, text="Out dir:").pack(side=tk.LEFT, padx=6)
        tk.Entry(top, textvariable=self.out_dir, width=35).pack(side=tk.LEFT)

        # UNet panel
        nnf = tk.LabelFrame(self, text="Neural Network (UNet)"); nnf.pack(side=tk.TOP, fill=tk.X, padx=6, pady=6)
        tk.Button(nnf, text="Train NN…", command=self.nn_train).pack(side=tk.LEFT, padx=6, pady=4)
        tk.Button(nnf, text="Apply NN…", command=self.nn_apply_and_show).pack(side=tk.LEFT, padx=6, pady=4)
        tk.Label(nnf, text="Target").pack(side=tk.LEFT, padx=4); tk.Entry(nnf, textvariable=self.target_size_var, width=6).pack(side=tk.LEFT)
        tk.Label(nnf, text="Val").pack(side=tk.LEFT, padx=4); tk.Entry(nnf, textvariable=self.val_ratio_var, width=6).pack(side=tk.LEFT)
        tk.Label(nnf, text="Batch").pack(side=tk.LEFT, padx=4); tk.Entry(nnf, textvariable=self.batch_size_var, width=6).pack(side=tk.LEFT)
        tk.Label(nnf, text="Base").pack(side=tk.LEFT, padx=4); tk.Entry(nnf, textvariable=self.base_var, width=6).pack(side=tk.LEFT)
        tk.Label(nnf, text="Device").pack(side=tk.LEFT, padx=4); tk.OptionMenu(nnf, self.device_var, "auto","cpu","cuda").pack(side=tk.LEFT)
        tk.Checkbutton(nnf, text="AMP (mixed precision)", variable=self.amp_var).pack(side=tk.LEFT, padx=6)
        tk.Label(nnf, text="NN thr").pack(side=tk.LEFT, padx=(20,2))
        tk.Scale(nnf, variable=self.nn_thresh_var, from_=0.1, to=0.95, resolution=0.01,
                 orient=tk.HORIZONTAL, length=140).pack(side=tk.LEFT)
        tk.Label(nnf, text="MinDist").pack(side=tk.LEFT, padx=(12,2))
        tk.Scale(nnf, variable=self.nn_mindist_var, from_=2, to=30, resolution=1,
                 orient=tk.HORIZONTAL, length=120).pack(side=tk.LEFT)
        tk.Button(nnf, text="Recompute from heat", command=self.nn_recompute_from_heat).pack(side=tk.LEFT, padx=8)

        # Detectron2 panel
        d2f = tk.LabelFrame(self, text="Detectron2"); d2f.pack(side=tk.TOP, fill=tk.X, padx=6, pady=6)
        tk.Button(d2f, text="Convert CSV→COCO…", command=self.d2_convert_coco).pack(side=tk.LEFT, padx=6, pady=4)
        tk.Button(d2f, text="Train D2…", command=self.d2_train).pack(side=tk.LEFT, padx=6, pady=4)
        tk.Button(d2f, text="Apply D2…", command=self.d2_apply_and_show).pack(side=tk.LEFT, padx=6, pady=4)
        tk.Label(d2f, text="D2 thr").pack(side=tk.LEFT, padx=(20,2))
        tk.Scale(d2f, variable=self.d2_thresh_var, from_=0.05, to=0.95, resolution=0.01,
                 orient=tk.HORIZONTAL, length=140).pack(side=tk.LEFT)
        tk.Label(d2f, text="Classes").pack(side=tk.LEFT, padx=(12,2))
        tk.Entry(d2f, textvariable=self.d2_classes_var, width=28).pack(side=tk.LEFT, padx=4)

        # Visibility toggles
        vis = tk.LabelFrame(self, text="Layers"); vis.pack(side=tk.TOP, fill=tk.X, padx=6, pady=4)
        tk.Checkbutton(vis, text="Show Auto (blue)",  variable=self.show_auto, command=self.render).pack(side=tk.LEFT, padx=8)
        tk.Checkbutton(vis, text="Show NN (purple)", variable=self.show_nn,   command=self.render).pack(side=tk.LEFT, padx=8)
        tk.Checkbutton(vis, text="Show D2 (orange)", variable=self.show_d2,   command=self.render).pack(side=tk.LEFT, padx=8)
        tk.Checkbutton(vis, text="Show POS (green)", variable=self.show_pos,  command=self.render).pack(side=tk.LEFT, padx=8)
        tk.Checkbutton(vis, text="Show NEG (red)",   variable=self.show_neg,  command=self.render).pack(side=tk.LEFT, padx=8)

        # Side panel – morph params
        side = tk.Frame(self); side.pack(side=tk.RIGHT, fill=tk.Y)
        self._add_param(side, "Scale", self.scale_var, 0.25, 1.0, 0.05, is_float=True)
        self._add_param(side, "Disk radius", self.disk_var, 2, 20, 1)
        self._add_param(side, "Min area", self.min_area_var, 10, 1000, 5)
        self._add_param(side, "Max area", self.max_area_var, 50, 5000, 10)
        self._add_param(side, "Aspect min", self.aspect_var, 1.0, 4.0, 0.1, is_float=True)
        self._add_param(side, "Eccentricity min", self.ecc_var, 0.0, 0.99, 0.01, is_float=True)
        self._add_param(side, "Close radius", self.close_var, 0, 6, 1)
        self._add_param(side, "Cross length", self.cross_var, 5, 30, 1)

        tk.Label(side, text="µm/pixel (orig):").pack(pady=(8,0))
        tk.Entry(side, textvariable=self.umpix_var).pack()
        tk.Label(side, text=HELP_TEXT, justify=tk.LEFT).pack(padx=6, pady=6, anchor='w')

        self.info = tk.Label(side, text="No image", justify=tk.LEFT, anchor='w')
        self.info.pack(fill=tk.X, padx=5, pady=10)

        # Canvas
        self.canvas = tk.Canvas(self, bg="black")
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # Mouse bindings
        self.canvas.bind("<ButtonPress-1>", self.on_lmb_press)
        self.canvas.bind("<B1-Motion>", self.on_lmb_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_lmb_release)
        self.canvas.bind("<ButtonPress-3>", self.on_rmb_press)
        self.canvas.bind("<B3-Motion>", self.on_rmb_drag)
        self.canvas.bind("<ButtonRelease-3>", self.on_rmb_release)
        self.canvas.bind("<Shift-Button-1>", self.on_shift_lmb_delete)
        self.canvas.bind("<Shift-Button-3>", self.on_shift_rmb_delete)

        print("[INFO] UI layout finished.")

    def _add_param(self, parent, label, var, frm, to, res, is_float=False):
        fr = tk.Frame(parent); fr.pack(padx=6, pady=2, fill=tk.X)
        tk.Label(fr, text=label).pack(side=tk.LEFT)
        tk.Scale(fr, variable=var, from_=frm, to=to, resolution=res,
                 orient=tk.HORIZONTAL, length=200).pack(side=tk.RIGHT)

    # --- File ops / state ---
    def open_images(self):
        print("[INFO] Open Images clicked…")
        files = filedialog.askopenfilenames(
            title="Select images",
            filetypes=[("Images","*.jpg *.jpeg *.png *.tif")])
        if not files:
            print("[INFO] No files selected.")
            return
        print(f"[INFO] Loaded {len(files)} files.")
        self.images = list(files); self.i = 0
        self.auto_points.clear(); self.nn_points.clear(); self.nn_heat.clear(); self.d2_boxes.clear()
        self.manual_pos.clear(); self.manual_neg.clear()
        img_dir = os.path.dirname(self.images[0])
        for p in self.images:
            name = os.path.basename(p); base, _ = os.path.splitext(name)
            man_csv = os.path.join(img_dir, f"{base}_manual.csv")
            pos, neg = [], []
            if os.path.exists(man_csv):
                try:
                    df = pd.read_csv(man_csv)
                    if {"x0","y0","x1","y1","label"}.issubset(df.columns):
                        for x0,y0,x1,y1,l in zip(df["x0"],df["y0"],df["x1"],df["y1"],df["label"]):
                            ((pos) if int(l)==1 else (neg)).append((float(x0),float(y0),float(x1),float(y1)))
                    elif {"x","y","label"}.issubset(df.columns):
                        box = 8
                        for x,y,l in zip(df["x"],df["y"],df["label"]):
                            x0,y0 = float(x)-box, float(y)-box
                            x1,y1 = float(x)+box, float(y)+box
                            ((pos) if int(l)==1 else (neg)).append((x0,y0,x1,y1))
                    elif {"x","y"}.issubset(df.columns):
                        box = 8
                        for x,y in zip(df["x"],df["y"]):
                            x0,y0 = float(x)-box, float(y)-box
                            x1,y1 = float(x)+box, float(y)+box
                            pos.append((x0,y0,x1,y1))
                except Exception as e:
                    print("[WARN] Failed to parse manual CSV:", man_csv, e)
            self.manual_pos[name] = pos; self.manual_neg[name] = neg
        self.render()

    def current_name(self): return os.path.basename(self.images[self.i]) if self.images else ""
    def current_gray(self):
        if not self.images: return None
        return load_gray(self.images[self.i], float(self.scale_var.get()))

    def auto_detect_current(self):
        if not self.images: 
            messagebox.showerror("Error","Load images first."); 
            return
        print("[INFO] Auto-detect (morph) on current image…")
        g = self.current_gray()
        p = DetectionParams(scale=float(self.scale_var.get()),
                            disk_radius=int(self.disk_var.get()),
                            min_area=int(self.min_area_var.get()),
                            max_area=int(self.max_area_var.get()),
                            aspect_min=float(self.aspect_var.get()),
                            ecc_min=float(self.ecc_var.get()),
                            close_radius=int(self.close_var.get()),
                            cross_len=int(self.cross_var.get()))
        auto_pts, _ = auto_detect(g, p)
        self.auto_points[self.current_name()] = auto_pts
        print(f"[INFO] Auto-detect found {len(auto_pts)} points.")
        self.render()

    def render(self):
        if not self.images:
            self.canvas.delete("all"); self.info.config(text="No image loaded."); return
        name = self.current_name(); g = self.current_gray()
        pil = gray_to_pil(g)

        if self.show_auto.get():
            for (x,y) in self.auto_points.get(name, []):
                draw_cross_on_pil(pil, x, y, L=int(self.cross_var.get()), color=(0,0,255), width=2)
        if self.show_nn.get():
            for (x,y) in self.nn_points.get(name, []):
                draw_cross_on_pil(pil, x, y, L=int(self.cross_var.get()), color=(200,0,200), width=2)
        if self.show_d2.get():
            boxes = self.d2_boxes.get(name, [])
            if boxes:
                from PIL import ImageDraw
                d = ImageDraw.Draw(pil)
                for (x0,y0,x1,y1,cls,score) in boxes:
                    d.rectangle((x0,y0,x1,y1), outline=ORANGE, width=2)
                    cx, cy = (x0+x1)/2.0, (y0+y1)/2.0
                    draw_cross_on_pil(pil, cx, cy, L=int(self.cross_var.get()), color=ORANGE, width=2)

        self.tk_img = ImageTk.PhotoImage(pil)
        self.canvas.delete("all")
        self.canvas.config(scrollregion=(0,0,pil.width,pil.height),
                           width=min(1100,pil.width), height=min(760,pil.height))
        self.canvas_img = self.canvas.create_image(0,0, anchor="nw", image=self.tk_img)

        if self.show_pos.get():
            for (x0,y0,x1,y1) in self.manual_pos.get(name, []):
                self.canvas.create_rectangle(x0,y0,x1,y1, outline="#00ff00", width=2, fill="#00ff00", stipple="gray50")
        if self.show_neg.get():
            for (x0,y0,x1,y1) in self.manual_neg.get(name, []):
                self.canvas.create_rectangle(x0,y0,x1,y1, outline="#ff0000", width=2, fill="#ff0000", stipple="gray50")

        auto_n = len(self.auto_points.get(name, []))
        nn_n   = len(self.nn_points.get(name, []))
        d2_n   = len(self.d2_boxes.get(name, []))
        pos_n  = len(self.manual_pos.get(name, []))
        neg_n  = len(self.manual_neg.get(name, []))
        area = compute_area_mm2(g.shape, float(self.scale_var.get()), float(self.umpix_var.get()))
        dens_nn = (nn_n/area) if area>0 else 0.0
        dens_d2 = (d2_n/area) if area>0 else 0.0
        self.info.config(text=(
            f"{name}\n{self.i+1}/{len(self.images)} | Auto: {auto_n} | NN: {nn_n} | D2: {d2_n} | POS: {pos_n} | NEG: {neg_n}\n"
            f"Area (mm²): {area:.6f}"
            + (f" | Density (NN): {dens_nn:.2f}/mm²" if area>0 else "")
            + (f" | Density (D2): {dens_d2:.2f}/mm²" if area>0 else "")
        ))

    # --- Rectangle interactions ---
    def on_lmb_press(self, event):
        if event.state & 0x0001: return  # ignore if Shift pressed
        self.drag_start = (event.x, event.y); self.drag_label = 1
        self.temp_rect_item = self.canvas.create_rectangle(event.x, event.y, event.x, event.y,
                                                           outline="#00ff00", width=2, fill="#00ff00", stipple="gray50")
    def on_lmb_drag(self, event):
        if self.temp_rect_item and self.drag_label==1:
            x0,y0 = self.drag_start; self.canvas.coords(self.temp_rect_item, x0,y0, event.x, event.y)
    def on_lmb_release(self, event):
        if self.drag_label!=1: return
        x0,y0 = self.drag_start; x1,y1 = event.x, event.y
        self.canvas.delete(self.temp_rect_item); self.temp_rect_item=None
        if abs(x1-x0)<3 and abs(y1-y0)<3:
            self._click_delete_rect(self.manual_pos, self.current_name(), event.x, event.y, 1)
        else:
            name = self.current_name(); rect = (x0,y0,x1,y1)
            self.manual_pos.setdefault(name, []).append(rect)
            self.undo_stack.append(("add_rect", name, 1, rect)); self.redo_stack.clear()
        self.drag_start=None; self.drag_label=None; self.render()

    def on_rmb_press(self, event):
        if event.state & 0x0001: return
        self.drag_start = (event.x, event.y); self.drag_label = 0
        self.temp_rect_item = self.canvas.create_rectangle(event.x, event.y, event.x, event.y,
                                                           outline="#ff0000", width=2, fill="#ff0000", stipple="gray50")
    def on_rmb_drag(self, event):
        if self.temp_rect_item and self.drag_label==0:
            x0,y0 = self.drag_start; self.canvas.coords(self.temp_rect_item, x0,y0, event.x, event.y)
    def on_rmb_release(self, event):
        if self.drag_label!=0: return
        x0,y0 = self.drag_start; x1,y1 = event.x, event.y
        self.canvas.delete(self.temp_rect_item); self.temp_rect_item=None
        if abs(x1-x0)<3 and abs(y1-y0)<3:
            self._click_delete_rect(self.manual_neg, self.current_name(), event.x, event.y, 0)
        else:
            name = self.current_name(); rect = (x0,y0,x1,y1)
            self.manual_neg.setdefault(name, []).append(rect)
            self.undo_stack.append(("add_rect", name, 0, rect)); self.redo_stack.clear()
        self.drag_start=None; self.drag_label=None; self.render()

    def _delete_nearest_rect(self, rects, name, x, y, thr=15):
        arr = rects.get(name, [])
        if not arr: return None
        idx, dmin = None, 1e9
        for i,(x0,y0,x1,y1) in enumerate(arr):
            cx,cy = (x0+x1)/2.0, (y0+y1)/2.0
            d = math.hypot(cx-x, cy-y)
            if d<dmin: idx, dmin = i, d
        if idx is not None and dmin <= thr:
            rect = arr.pop(idx); rects[name] = arr; return rect
        return None

    def _click_delete_rect(self, store, name, x, y, label):
        arr = store.get(name, []); target_idx = None
        for i,(x0,y0,x1,y1) in enumerate(arr):
            if min(x0,x1) <= x <= max(x0,x1) and min(y0,y1) <= y <= max(y0,y1):
                target_idx = i; break
        rect = None
        if target_idx is not None: rect = arr.pop(target_idx); store[name] = arr
        else: rect = self._delete_nearest_rect(store, name, x, y)
        if rect is None: return
        what = "POS" if label==1 else "NEG"
        if messagebox.askyesno("Delete rectangle", f"Delete this {what} rectangle?"):
            self.undo_stack.append(("del_rect", name, label, rect)); self.redo_stack.clear()
        else:
            store.setdefault(name, []).append(rect)

    def on_shift_lmb_delete(self, event):
        rect = self._delete_nearest_rect(self.manual_pos, self.current_name(), event.x, event.y)
        if rect is not None:
            self.undo_stack.append(("del_rect", self.current_name(), 1, rect)); self.redo_stack.clear(); self.render()
    def on_shift_rmb_delete(self, event):
        rect = self._delete_nearest_rect(self.manual_neg, self.current_name(), event.x, event.y)
        if rect is not None:
            self.undo_stack.append(("del_rect", self.current_name(), 0, rect)); self.redo_stack.clear(); self.render()

    # --- Clear actions ---
    def clear_pos_this(self):
        name = self.current_name(); arr = self.manual_pos.get(name, [])
        if not arr: return
        if not messagebox.askyesno("Clear POS", f"Clear {len(arr)} POS rectangles on this image?"): return
        self.undo_stack.append(("bulk_del", name, 1, arr.copy())); self.redo_stack.clear()
        self.manual_pos[name] = []; self.render()
    def clear_neg_this(self):
        name = self.current_name(); arr = self.manual_neg.get(name, [])
        if not arr: return
        if not messagebox.askyesno("Clear NEG", f"Clear {len(arr)} NEG rectangles on this image?"): return
        self.undo_stack.append(("bulk_del", name, 0, arr.copy())); self.redo_stack.clear()
        self.manual_neg[name] = []; self.render()
    def clear_all_this(self):
        name = self.current_name(); pos = self.manual_pos.get(name, []); neg = self.manual_neg.get(name, [])
        if not pos and not neg: return
        if not messagebox.askyesno("Clear ALL", f"Clear all rectangles on {name}?"): return
        self.undo_stack.append(("bulk_del_both", name, None, (pos.copy(), neg.copy()))); self.redo_stack.clear()
        self.manual_pos[name] = []; self.manual_neg[name] = []; self.render()
    def clear_all_all(self):
        total = sum(len(self.manual_pos.get(os.path.basename(p), [])) + len(self.manual_neg.get(os.path.basename(p), [])) for p in self.images)
        if total==0: return
        if not messagebox.askyesno("Clear ALL (ALL images)", f"Clear ALL rectangles on ALL images ({total} rects)?"): return
        snapshot = { "pos": {k:v.copy() for k,v in self.manual_pos.items()},
                     "neg": {k:v.copy() for k,v in self.manual_neg.items()} }
        self.undo_stack.append(("bulk_del_all", None, None, snapshot)); self.redo_stack.clear()
        for p in self.images:
            n = os.path.basename(p); self.manual_pos[n]=[]; self.manual_neg[n]=[]
        self.render()

    # --- Undo/redo ---
    def undo(self):
        if not self.undo_stack: return
        typ, name, label, payload = self.undo_stack.pop()
        if typ=="add_rect":
            store = self.manual_pos if label==1 else self.manual_neg
            try: store[name].remove(payload)
            except Exception: pass
            self.redo_stack.append((typ,name,label,payload))
        elif typ=="del_rect":
            store = self.manual_pos if label==1 else self.manual_neg
            store.setdefault(name, []).append(payload)
            self.redo_stack.append((typ,name,label,payload))
        elif typ=="bulk_del":
            store = self.manual_pos if label==1 else self.manual_neg
            store[name] = payload
            self.redo_stack.append((typ,name,label,payload))
        elif typ=="bulk_del_both":
            pos, neg = payload; self.manual_pos[name] = pos; self.manual_neg[name] = neg
            self.redo_stack.append((typ,name,label,payload))
        elif typ=="bulk_del_all":
            snap = payload; self.manual_pos = {k:v.copy() for k,v in snap["pos"].items()}; self.manual_neg = {k:v.copy() for k,v in snap["neg"].items()}
            self.redo_stack.append((typ,name,label,payload))
        self.render()
    def redo(self):
        if not self.redo_stack: return
        typ, name, label, payload = self.redo_stack.pop()
        if typ=="add_rect":
            store = self.manual_pos if label==1 else self.manual_neg
            store.setdefault(name, []).append(payload)
            self.undo_stack.append((typ,name,label,payload))
        elif typ=="del_rect":
            store = self.manual_pos if label==1 else self.manual_neg
            try: store[name].remove(payload)
            except Exception: pass
            self.undo_stack.append((typ,name,label,payload))
        elif typ=="bulk_del":
            store = self.manual_pos if label==1 else self.manual_neg
            store[name] = []
            self.undo_stack.append((typ,name,label,payload))
        elif typ=="bulk_del_both":
            self.manual_pos[name] = []; self.manual_neg[name] = []
            self.undo_stack.append((typ,name,label,payload))
        elif typ=="bulk_del_all":
            for p in self.images:
                n = os.path.basename(p); self.manual_pos[n]=[]; self.manual_neg[n]=[]
            self.undo_stack.append((typ,name,label,payload))
        self.render()

    # --- Save/export ---
    def prev_image(self):
        if not self.images: return
        self.save_current(); self.i = (self.i - 1) % len(self.images); self.render()
    def next_image(self):
        if not self.images: return
        self.save_current(); self.i = (self.i + 1) % len(self.images); self.render()
    def on_save_key(self, event): self.save_current()

    def save_current(self):
        if not self.images: 
            messagebox.showerror("Error","No images loaded."); 
            return
        name = self.current_name(); img_dir = os.path.dirname(self.images[self.i])
        base, _ = os.path.splitext(name)
        man_csv = os.path.join(img_dir, f"{base}_manual.csv")
        rows = []
        for (x0,y0,x1,y1) in self.manual_pos.get(name, []): rows.append({"x0":x0,"y0":y0,"x1":x1,"y1":y1,"label":1})
        for (x0,y0,x1,y1) in self.manual_neg.get(name, []): rows.append({"x0":x0,"y0":y0,"x1":x1,"y1":y1,"label":0})
        pd.DataFrame(rows).to_csv(man_csv, index=False)
        print(f"[INFO] Saved manual rectangles → {man_csv}")
        messagebox.showinfo("Saved", f"Manual rectangles saved:\n{man_csv}")

    def export_final(self):
        if not self.images: 
            messagebox.showerror("Error","No images loaded."); 
            return
        print("[INFO] Export final overlays + CSV…")
        out_base = self.out_dir.get(); final_dir = os.path.join(out_base, "overlays_final")
        os.makedirs(final_dir, exist_ok=True)
        rows = []
        for path in self.images:
            name = os.path.basename(path)
            g = load_gray(path, float(self.scale_var.get()))
            auto = self.auto_points.get(name, [])
            pos_rects = self.manual_pos.get(name, [])
            final_png = os.path.join(final_dir, name.replace(".jpg","_final.png").replace(".png","_final.png"))
            pil = gray_to_pil(g)
            # Auto
            for (x,y) in auto:
                draw_cross_on_pil(pil, x, y, L=int(self.cross_var.get()), color=(0,0,255), width=2)
            # NN
            for (x,y) in self.nn_points.get(name, []):
                draw_cross_on_pil(pil, x, y, L=int(self.cross_var.get()), color=(200,0,200), width=2)
            # D2 boxes
            from PIL import ImageDraw
            d = ImageDraw.Draw(pil)
            for (x0,y0,x1,y1,cls,score) in self.d2_boxes.get(name, []):
                d.rectangle((x0,y0,x1,y1), outline=ORANGE, width=2)
                cx, cy = (x0+x1)/2.0, (y0+y1)/2.0
                draw_cross_on_pil(pil, cx, cy, L=int(self.cross_var.get()), color=ORANGE, width=2)
            # Manual
            for (x0,y0,x1,y1) in pos_rects:
                d.rectangle((x0,y0,x1,y1), outline=(0,255,0), width=2)
            for (x0,y0,x1,y1) in self.manual_neg.get(name, []):
                d.rectangle((x0,y0,x1,y1), outline=(255,0,0), width=2)
            pil.save(final_png)

            area_mm2 = compute_area_mm2(g.shape, float(self.scale_var.get()), float(self.umpix_var.get()))
            total_count = len(auto) + len(pos_rects)
            dens = (total_count/area_mm2) if area_mm2>0 else ""
            rows.append({
                "image": name,
                "auto_count": len(auto),
                "manual_pos_rects": len(pos_rects),
                "nn_count": len(self.nn_points.get(name, [])),
                "d2_count": len(self.d2_boxes.get(name, [])),
                "total_count_rule_auto_plus_pos": total_count,
                "area_mm2": round(area_mm2,6) if area_mm2>0 else "",
                "density_stomata_per_mm2": round(dens,2) if area_mm2>0 else "",
                "final_overlay": final_png
            })
        csv_path = os.path.join(out_base, "stomata_counts_final.csv")
        pd.DataFrame(rows).to_csv(csv_path, index=False)
        print(f"[INFO] Final CSV saved → {csv_path}")
        messagebox.showinfo("Export finished", f"CSV saved to:\n{csv_path}")

    # --- UNet ---
    def _has_any_pos_rect(self, img_dir, ext):
        for p in self.images:
            name = os.path.basename(p); base, e = os.path.splitext(name)
            if e.lower() != ext.lower(): continue
            man_csv = os.path.join(img_dir, f"{base}_manual.csv")
            if os.path.exists(man_csv):
                try:
                    df = pd.read_csv(man_csv)
                    if {"x0","y0","x1","y1","label"}.issubset(df.columns) and (df["label"]==1).sum()>0: return True
                    elif {"x","y","label"}.issubset(df.columns) and (df["label"]==1).sum()>0: return True
                    elif {"x","y"}.issubset(df.columns) and len(df)>0: return True
                except Exception: pass
        return False

    def nn_train(self):
        print("[INFO] Train NN clicked…")
        if not self.images: messagebox.showerror("Error","Load images first."); return
        img_dir = os.path.dirname(self.images[0]); ext = os.path.splitext(self.images[0])[1].lower() or ".jpg"
        pattern = os.path.join(img_dir, f"*{ext}")
        if not self._has_any_pos_rect(img_dir, ext):
            messagebox.showerror("No labels","Need at least one POS rectangle. Save [S] first."); return
        model_out = filedialog.asksaveasfilename(title="Save model", defaultextension=".pth",
                                                 filetypes=[("PyTorch model",".pth")], initialfile="stomata_nn_model_rects.pth")
        if not model_out: return
        cmd = [sys.executable, "stomata_nn_train.py",
               "--pattern", pattern, "--manual-dir", img_dir,
               "--scale", str(self.scale_var.get()),
               "--epochs", "20",
               "--batch-size", str(self.batch_size_var.get()), "--lr","0.001",
               "--target-size", str(self.target_size_var.get()),
               "--val-ratio", str(self.val_ratio_var.get()),
               "--device", self.device_var.get(), "--base", str(self.base_var.get()),
               "--augment"]
        if self.amp_var.get(): cmd.append("--amp")
        _print_cmd(cmd)
        env = os.environ.copy()
        if self.device_var.get()=="cuda": env["PYTORCH_CUDA_ALLOC_CONF"]="expandable_segments:True"
        threading.Thread(target=self._run_subprocess, args=(cmd, "Training finished", env), daemon=True).start()
        messagebox.showinfo("Training started", f"Images: {pattern}\nLabels: {img_dir}\nDevice: {self.device_var.get()}")

    def _infer_thread(self, model_path, out_dir):
        try:
            print("[INFO] NN inference thread started…")
            ckpt = torch.load(model_path, map_location="cpu")
            meta = ckpt.get("meta", {})
            base = int(self.base_var.get()) if self.base_var.get() else int(meta.get("base", 8))
            device = "cuda" if (self.device_var.get()=="cuda" and torch.cuda.is_available()) else ("cpu" if self.device_var.get()=="cpu" else ("cuda" if torch.cuda.is_available() else "cpu"))
            model = build_model(base=base, num_classes=2)
            model.load_state_dict(ckpt["model"]); model.to(device)

            os.makedirs(out_dir, exist_ok=True)
            overlay_dir = os.path.join(out_dir, "overlays_nn"); os.makedirs(overlay_dir, exist_ok=True)

            self.nn_heat.clear(); self.nn_points.clear()
            rows = []
            for path in self.images:
                name = os.path.basename(path)
                g = load_gray_scaled(path, float(self.scale_var.get()))
                heat = predict_stomata_map(model, g, device=device)
                self.nn_heat[name] = heat

                thr = float(self.nn_thresh_var.get()); md = int(self.nn_mindist_var.get())
                pts = extract_peaks(heat, threshold=thr, min_distance=md)
                self.nn_points[name] = pts

                pil = gray_to_pil(g)
                for (x,y) in pts:
                    draw_cross_on_pil(pil, x, y, L=int(self.cross_var.get()), color=(200,0,200), width=2)
                out_png = os.path.join(overlay_dir, name.replace(".jpg","_nn.png").replace(".png","_nn.png"))
                pil.save(out_png)

                area_mm2 = compute_area_mm2(g.shape, float(self.scale_var.get()), float(self.umpix_var.get()))
                density = (len(pts)/area_mm2) if area_mm2>0 else ""
                rows.append({"image": name, "nn_count": len(pts),
                             "area_mm2": round(area_mm2,6) if area_mm2>0 else "",
                             "density_stomata_per_mm2": round(density,2) if area_mm2>0 else "",
                             "overlay_nn": out_png})

            pd.DataFrame(rows).to_csv(os.path.join(out_dir, "stomata_nn_predictions.csv"), index=False)
            self.after(0, lambda: (self.render(), messagebox.showinfo("NN inference", "Done. Results on screen and saved to disk.")))
        except Exception as e:
            self.after(0, lambda: messagebox.showerror("Inference error", str(e)))

    def nn_apply_and_show(self):
        print("[INFO] Apply NN clicked…")
        if not self.images: messagebox.showerror("Error","Load images first."); return
        model_path = filedialog.askopenfilename(title="Select model", filetypes=[("PyTorch model",".pth")])
        if not model_path: return
        out_dir = filedialog.askdirectory(title="Select output directory")
        if not out_dir: return
        threading.Thread(target=self._infer_thread, args=(model_path, out_dir), daemon=True).start()
        messagebox.showinfo("Inference started", "NN inference started in background.")

    def nn_recompute_from_heat(self):
        print("[INFO] Recompute from heat clicked…")
        if not self.nn_heat:
            messagebox.showwarning("No heatmaps", "Run Apply NN… first to compute heatmaps.")
            return
        thr = float(self.nn_thresh_var.get()); md = int(self.nn_mindist_var.get())
        for name, heat in self.nn_heat.items():
            self.nn_points[name] = extract_peaks(heat, threshold=thr, min_distance=md)
        self.render()

    # --- Detectron2 ---
    def d2_convert_coco(self):
        print("[INFO] D2: Convert CSV→COCO clicked…")
        if not self.images: messagebox.showerror("Error","Load images first."); return
        img_dir = os.path.dirname(self.images[0])
        ext = os.path.splitext(self.images[0])[1].lower() or ".jpg"
        pattern = os.path.join(img_dir, f"*{ext}")
        out_json = filedialog.asksaveasfilename(title="Save COCO JSON", defaultextension=".json",
                                                filetypes=[("JSON",".json")], initialfile="stomata_coco.json")
        if not out_json: return
        converter = os.path.join(os.getcwd(), "stomata_detectron_coco_convert.py")
        if not os.path.exists(converter):
            messagebox.showwarning("Converter missing",
                                   "stomata_detectron_coco_convert.py not found in current folder.\n"
                                   "Please place the converter script here or generate COCO externally.")
            print("[WARN] Converter script not found:", converter)
            return
        cmd = [sys.executable, converter,
               "--pattern", pattern, "--manual-dir", img_dir,
               "--out", out_json, "--fallback-box", "6",
               "--categories", self.d2_classes_var.get() or "stoma"]
        _print_cmd(cmd)
        threading.Thread(target=self._run_subprocess, args=(cmd, "COCO JSON saved", None), daemon=True).start()

    def d2_train(self):
        print("[INFO] D2: Train clicked…")
        if not self.images: messagebox.showerror("Error","Load images first."); return
        coco_json = filedialog.askopenfilename(title="Select COCO JSON", filetypes=[("JSON",".json")])
        if not coco_json: return
        images_dir = os.path.dirname(self.images[0])
        config = filedialog.askopenfilename(title="Select Detectron2 config (.yaml)", filetypes=[("YAML",".yaml")])
        if not config: return
        out_dir = filedialog.askdirectory(title="Select output directory for Detectron2 model")
        if not out_dir: return
        num_classes = len([s for s in (self.d2_classes_var.get() or "stoma").split(",") if s.strip()])
        cmd = [sys.executable, "stomata_detectron_train.py",
               "--coco-json", coco_json, "--images-dir", images_dir,
               "--config", config, "--out-dir", out_dir,
               "--num-classes", str(num_classes),
               "--max-iter", "2000", "--lr","0.00025","--batch","2","--device", self.device_var.get(),"--use-pretrained"]
        _print_cmd(cmd)
        threading.Thread(target=self._run_subprocess, args=(cmd, "Detectron2 training finished", None), daemon=True).start()
        messagebox.showinfo("Training started", f"D2 training started. Out: {out_dir}")

    def _d2_infer_thread(self, config, weights, out_dir):
        try:
            print("[INFO] D2 inference thread started…")
            img_dir = os.path.dirname(self.images[0])
            ext = os.path.splitext(self.images[0])[1].lower() or ".jpg"
            pattern = os.path.join(img_dir, f"*{ext}")
            classes_arg = self.d2_classes_var.get() or "stoma"
            infer_script = os.path.join(os.getcwd(), "stomata_detectron_infer.py")
            if not os.path.exists(infer_script):
                raise RuntimeError("stomata_detectron_infer.py not found in current folder.")
            cmd = [sys.executable, infer_script,
                   "--config", config, "--weights", weights,
                   "--pattern", pattern, "--out-dir", out_dir,
                   "--score-thresh", str(self.d2_thresh_var.get()),
                   "--um-per-pixel", str(float(self.umpix_var.get()) if self.umpix_var.get()>0 else 0.0),
                   "--scale", str(float(self.scale_var.get())),
                   "--class-names", classes_arg]
            _print_cmd(cmd)
            self._run_subprocess(cmd, None)

            # Load detections CSV to memory for rendering
            det_csv = os.path.join(out_dir, "stomata_detectron_detections.csv")
            if os.path.exists(det_csv):
                df = pd.read_csv(det_csv)
                d2_map = {}
                for name, sub in df.groupby("image"):
                    boxes = []
                    for _,r in sub.iterrows():
                        boxes.append((float(r["x0"]), float(r["y0"]), float(r["x1"]), float(r["y1"]),
                                      int(r.get("cls",0)), float(r.get("score",0.0))))
                    d2_map[name] = boxes
                self.d2_boxes = d2_map
            self.after(0, lambda: (self.render(), messagebox.showinfo("D2 inference", "Done. Results on screen and saved to disk.")))
        except Exception as e:
            self.after(0, lambda: messagebox.showerror("D2 inference error", str(e)))

    def d2_apply_and_show(self):
        print("[INFO] D2: Apply clicked…")
        if not self.images: messagebox.showerror("Error","Load images first."); return
        config = filedialog.askopenfilename(title="Select Detectron2 config (.yaml)", filetypes=[("YAML",".yaml")])
        if not config: return
        weights = filedialog.askopenfilename(title="Select Detectron2 weights (.pth)", filetypes=[("PyTorch model",".pth")])
        if not weights: return
        out_dir = filedialog.askdirectory(title="Select D2 output directory")
        if not out_dir: return
        threading.Thread(target=self._d2_infer_thread, args=(config, weights, out_dir), daemon=True).start()
        messagebox.showinfo("Inference started", "Detectron2 inference started in background.")

    # --- Subprocess helper ---
    def _run_subprocess(self, cmd, done_message, env=None):
        try:
            _print_cmd(cmd)
            subprocess.run(cmd, check=True, env=env)
        except subprocess.CalledProcessError as e:
            messagebox.showerror("Error", f"Command failed:\n{' '.join(cmd)}\n{e}")
        except Exception as e:
            messagebox.showerror("Error", f"{e}")
        else:
            if done_message:
                messagebox.showinfo("Done", done_message)

def main():
    print("[INFO] Launching Stomata GUI…")
    app = StomataGUI()
    print("[INFO] GUI initialized successfully.")
    print("[INFO] Entering Tkinter main loop.")
    app.mainloop()

if __name__ == "__main__":
    main()
