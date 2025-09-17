
#!/usr/bin/env python3
import os, sys, subprocess, threading, math, json
import tkinter as tk
from tkinter import filedialog, messagebox
import pandas as pd
from PIL import Image, ImageTk
from stomata_core import DetectionParams, load_gray, auto_detect, save_all_red, gray_to_pil, compute_area_mm2, draw_cross_on_pil
from stomata_nn_core import load_gray_scaled, build_model, predict_stomata_map, extract_peaks
import torch

HELP_TEXT = "Drag LMB: add POS (green rect) | Drag RMB: add NEG (red rect)\nClick LMB on POS / RMB on NEG: delete with confirm\nShift+LMB / Shift+RMB: delete nearest POS/NEG (no confirm)\nCtrl+Z / Ctrl+Y: Undo / Redo"

class StomataGUI(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Stomata Counter – Rects + NN overlay (purple) [tunable]")
        self.geometry("1320x960")
        self.params = DetectionParams()
        self.images = []
        self.i = 0
        self.auto_points = {}
        self.nn_points = {}
        self.nn_heat = {}      # <-- store heatmaps to re-threshold
        self.manual_pos = {}
        self.manual_neg = {}

        self.scale_var = tk.DoubleVar(value=self.params.scale)
        self.disk_var = tk.IntVar(value=self.params.disk_radius)
        self.min_area_var = tk.IntVar(value=self.params.min_area)
        self.max_area_var = tk.IntVar(value=self.params.max_area)
        self.aspect_var = tk.DoubleVar(value=self.params.aspect_min)
        self.ecc_var = tk.DoubleVar(value=self.params.ecc_min)
        self.close_var = tk.IntVar(value=self.params.close_radius)
        self.cross_var = tk.IntVar(value=self.params.cross_len)
        self.umpix_var = tk.DoubleVar(value=0.0)

        # Layer visibility
        self.show_auto = tk.BooleanVar(value=True)
        self.show_nn = tk.BooleanVar(value=True)
        self.show_pos = tk.BooleanVar(value=True)
        self.show_neg = tk.BooleanVar(value=True)

        # NN settings
        self.target_size_var = tk.IntVar(value=768)
        self.val_ratio_var = tk.DoubleVar(value=0.2)
        self.batch_size_var = tk.IntVar(value=1)
        self.base_var = tk.IntVar(value=8)
        self.device_var = tk.StringVar(value="auto")
        self.amp_var = tk.BooleanVar(value=True)
        self.nn_thresh_var = tk.DoubleVar(value=0.55)   # stricter default
        self.nn_mindist_var = tk.IntVar(value=8)        # bigger spacing default

        # Hybrid options
        self.hybrid_alpha_var = tk.DoubleVar(value=0.6)
        self.hybrid_thr_var = tk.DoubleVar(value=0.5)
        self.hybrid_fusion_var = tk.StringVar(value="avg")
        self.hybrid_tta_var = tk.BooleanVar(value=False)
        self.hybrid_ms_scales_var = tk.StringVar(value="1.0")
        self.hybrid_save_heat_var = tk.BooleanVar(value=False)
        self.stoma_um_var = tk.DoubleVar(value=20.0)

        self.out_dir = tk.StringVar(value=os.path.abspath("./out_gui"))
        os.makedirs(self.out_dir.get(), exist_ok=True)

        self.undo_stack = []; self.redo_stack = []

        self._build_ui()

        # canvas state
        self.canvas_img = None
        self.drag_start = None
        self.drag_label = None
        self.temp_rect_item = None

        # bindings
        self.bind_all("<Key-s>", self.on_save_key)
        self.bind_all("<Key-n>", lambda e: self.next_image())
        self.bind_all("<Key-p>", lambda e: self.prev_image())
        self.bind_all("<Control-z>", lambda e: self.undo())
        self.bind_all("<Control-y>", lambda e: self.redo())

    def _build_ui(self):
        top = tk.Frame(self); top.pack(side=tk.TOP, fill=tk.X)
        tk.Button(top, text="Open Images…", command=self.open_images).pack(side=tk.LEFT, padx=5, pady=5)
        tk.Button(top, text="Prev [P]", command=self.prev_image).pack(side=tk.LEFT, padx=2)
        tk.Button(top, text="Next [N]", command=self.next_image).pack(side=tk.LEFT, padx=2)
        tk.Button(top, text="Auto Detect (morph)", command=self.auto_detect_current).pack(side=tk.LEFT, padx=10)
        tk.Button(top, text="Save [S]", command=self.save_current).pack(side=tk.LEFT, padx=2)
        tk.Button(top, text="Export FINAL CSV + Overlays", command=self.export_final).pack(side=tk.LEFT, padx=10)
        tk.Label(top, text="Out dir:").pack(side=tk.LEFT, padx=6)
        tk.Entry(top, textvariable=self.out_dir, width=35).pack(side=tk.LEFT)

        nnf = tk.LabelFrame(self, text="Neural Network"); nnf.pack(side=tk.TOP, fill=tk.X, padx=6, pady=6)
        tk.Button(nnf, text="Train NN…", command=self.nn_train).pack(side=tk.LEFT, padx=6, pady=4)
        tk.Button(nnf, text="Apply NN…", command=self.nn_apply_and_show).pack(side=tk.LEFT, padx=6, pady=4)
        tk.Button(nnf, text="Run Hybrid…", command=self.hybrid_run).pack(side=tk.LEFT, padx=6, pady=4)
        tk.Label(nnf, text="α").pack(side=tk.LEFT, padx=(12,2))
        tk.Scale(nnf, variable=self.hybrid_alpha_var, from_=0.0, to=1.0, resolution=0.05, orient=tk.HORIZONTAL, length=100).pack(side=tk.LEFT)
        tk.Label(nnf, text="H thr").pack(side=tk.LEFT, padx=(8,2))
        tk.Scale(nnf, variable=self.hybrid_thr_var, from_=0.1, to=0.9, resolution=0.01, orient=tk.HORIZONTAL, length=120).pack(side=tk.LEFT)
        tk.Label(nnf, text="Fusion").pack(side=tk.LEFT, padx=(8,2))
        tk.OptionMenu(nnf, self.hybrid_fusion_var, "avg","product").pack(side=tk.LEFT)
        tk.Checkbutton(nnf, text="TTA", variable=self.hybrid_tta_var).pack(side=tk.LEFT, padx=6)
        tk.Label(nnf, text="MS").pack(side=tk.LEFT, padx=(8,2))
        tk.Entry(nnf, textvariable=self.hybrid_ms_scales_var, width=10).pack(side=tk.LEFT)
        tk.Label(nnf, text="Stoma µm").pack(side=tk.LEFT, padx=(10,2))
        tk.Entry(nnf, textvariable=self.stoma_um_var, width=6).pack(side=tk.LEFT)
        tk.Checkbutton(nnf, text="Save heat", variable=self.hybrid_save_heat_var).pack(side=tk.LEFT, padx=6)
        tk.Label(nnf, text="Target").pack(side=tk.LEFT, padx=4); tk.Entry(nnf, textvariable=self.target_size_var, width=6).pack(side=tk.LEFT)
        tk.Label(nnf, text="Val").pack(side=tk.LEFT, padx=4); tk.Entry(nnf, textvariable=self.val_ratio_var, width=6).pack(side=tk.LEFT)
        tk.Label(nnf, text="Batch").pack(side=tk.LEFT, padx=4); tk.Entry(nnf, textvariable=self.batch_size_var, width=6).pack(side=tk.LEFT)
        tk.Label(nnf, text="Base").pack(side=tk.LEFT, padx=4); tk.Entry(nnf, textvariable=self.base_var, width=6).pack(side=tk.LEFT)
        tk.Label(nnf, text="Device").pack(side=tk.LEFT, padx=4); tk.OptionMenu(nnf, self.device_var, "auto","cpu","cuda").pack(side=tk.LEFT)
        tk.Checkbutton(nnf, text="AMP (mixed precision)", variable=self.amp_var).pack(side=tk.LEFT, padx=6)
        # New: tunable threshold + min-dist + recompute
        tk.Label(nnf, text="NN thr").pack(side=tk.LEFT, padx=(20,2))
        tk.Scale(nnf, variable=self.nn_thresh_var, from_=0.1, to=0.95, resolution=0.01, orient=tk.HORIZONTAL, length=140).pack(side=tk.LEFT)
        tk.Label(nnf, text="MinDist").pack(side=tk.LEFT, padx=(12,2))
        tk.Scale(nnf, variable=self.nn_mindist_var, from_=2, to=30, resolution=1, orient=tk.HORIZONTAL, length=120).pack(side=tk.LEFT)
        tk.Button(nnf, text="Recompute from heat", command=self.nn_recompute_from_heat).pack(side=tk.LEFT, padx=8)

        vis = tk.LabelFrame(self, text="Layers"); vis.pack(side=tk.TOP, fill=tk.X, padx=6, pady=4)
        tk.Checkbutton(vis, text="Show Auto (blue)", variable=self.show_auto, command=self.render).pack(side=tk.LEFT, padx=8)
        tk.Checkbutton(vis, text="Show NN (purple)", variable=self.show_nn, command=self.render).pack(side=tk.LEFT, padx=8)
        tk.Checkbutton(vis, text="Show POS (green)", variable=self.show_pos, command=self.render).pack(side=tk.LEFT, padx=8)
        tk.Checkbutton(vis, text="Show NEG (red)", variable=self.show_neg, command=self.render).pack(side=tk.LEFT, padx=8)

        edit = tk.LabelFrame(self, text="Edit rectangles"); edit.pack(side=tk.TOP, fill=tk.X, padx=6, pady=4)
        tk.Button(edit, text="Clear POS (this image)", command=self.clear_pos_this).pack(side=tk.LEFT, padx=4)
        tk.Button(edit, text="Clear NEG (this image)", command=self.clear_neg_this).pack(side=tk.LEFT, padx=4)
        tk.Button(edit, text="Clear ALL (this image)", command=self.clear_all_this).pack(side=tk.LEFT, padx=4)
        tk.Button(edit, text="Clear ALL (ALL images)", command=self.clear_all_all).pack(side=tk.LEFT, padx=4)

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

    def _add_param(self, parent, label, var, frm, to, res, is_float=False):
        fr = tk.Frame(parent); fr.pack(padx=6, pady=2, fill=tk.X)
        tk.Label(fr, text=label).pack(side=tk.LEFT)
        tk.Scale(fr, variable=var, from_=frm, to=to, resolution=res, orient=tk.HORIZONTAL, length=200).pack(side=tk.RIGHT)

    def open_images(self):
        files = filedialog.askopenfilenames(title="Select images", filetypes=[("Images","*.jpg *.jpeg *.png *.tif")])
        if not files: return
        self.images = list(files); self.i = 0
        self.auto_points.clear(); self.nn_points.clear(); self.nn_heat.clear(); self.manual_pos.clear(); self.manual_neg.clear()
        # load existing rect CSVs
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
                except Exception: pass
            self.manual_pos[name] = pos; self.manual_neg[name] = neg
        self.render()

    def current_name(self): return os.path.basename(self.images[self.i]) if self.images else ""
    def current_gray(self):
        if not self.images: return None
        return load_gray(self.images[self.i], float(self.scale_var.get()))

    def auto_detect_current(self):
        if not self.images: return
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
        self.auto_points[self.current_name()] = auto_pts; self.render()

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

        self.tk_img = ImageTk.PhotoImage(pil)
        self.canvas.delete("all")
        self.canvas.config(scrollregion=(0,0,pil.width,pil.height), width=min(1000,pil.width), height=min(720,pil.height))
        self.canvas_img = self.canvas.create_image(0,0, anchor="nw", image=self.tk_img)

        if self.show_pos.get():
            for (x0,y0,x1,y1) in self.manual_pos.get(name, []):
                self.canvas.create_rectangle(x0,y0,x1,y1, outline="#00ff00", width=2, fill="#00ff00", stipple="gray50")
        if self.show_neg.get():
            for (x0,y0,x1,y1) in self.manual_neg.get(name, []):
                self.canvas.create_rectangle(x0,y0,x1,y1, outline="#ff0000", width=2, fill="#ff0000", stipple="gray50")

        auto_n = len(self.auto_points.get(name, []))
        nn_n = len(self.nn_points.get(name, []))
        pos_n = len(self.manual_pos.get(name, []))
        neg_n = len(self.manual_neg.get(name, []))
        area = compute_area_mm2(g.shape, float(self.scale_var.get()), float(self.umpix_var.get()))
        dens_nn = (nn_n/area) if area>0 else 0.0
        self.info.config(text=f"{name}\n{self.i+1}/{len(self.images)} | Auto: {auto_n}  |  NN: {nn_n}  |  POS rects: {pos_n}  |  NEG rects: {neg_n}\n"
                              f"Area (mm²): {area:.6f}" + (f" | Density (NN): {dens_nn:.2f}/mm²" if area>0 else ""))

    # --- rectangle handlers (same as before, omitted comments to save space) ---
    def on_lmb_press(self, event):
        if event.state & 0x0001: return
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

    # clear buttons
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

    # undo/redo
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

    # save/export
    def prev_image(self):
        if not self.images: return
        self.save_current(); self.i = (self.i - 1) % len(self.images); self.render()
    def next_image(self):
        if not self.images: return
        self.save_current(); self.i = (self.i + 1) % len(self.images); self.render()
    def on_save_key(self, event): self.save_current()

    def save_current(self):
        if not self.images: return
        name = self.current_name(); img_dir = os.path.dirname(self.images[self.i])
        base, _ = os.path.splitext(name)
        man_csv = os.path.join(img_dir, f"{base}_manual.csv")
        rows = []
        for (x0,y0,x1,y1) in self.manual_pos.get(name, []): rows.append({"x0":x0,"y0":y0,"x1":x1,"y1":y1,"label":1})
        for (x0,y0,x1,y1) in self.manual_neg.get(name, []): rows.append({"x0":x0,"y0":y0,"x1":x1,"y1":y1,"label":0})
        pd.DataFrame(rows).to_csv(man_csv, index=False)
        messagebox.showinfo("Saved", f"Manual rectangles saved:\n{man_csv}")

    def export_final(self):
        if not self.images: messagebox.showerror("Error","No images loaded."); return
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
            for (x,y) in auto:
                draw_cross_on_pil(pil, x, y, L=int(self.cross_var.get()), color=(0,0,255), width=2)
            for (x,y) in self.nn_points.get(name, []):
                draw_cross_on_pil(pil, x, y, L=int(self.cross_var.get()), color=(200,0,200), width=2)
            from PIL import ImageDraw
            d = ImageDraw.Draw(pil)
            for (x0,y0,x1,y1) in pos_rects:
                d.rectangle((x0,y0,x1,y1), outline=(0,255,0), width=2)
            for (x0,y0,x1,y1) in self.manual_neg.get(name, []):
                d.rectangle((x0,y0,x1,y1), outline=(255,0,0), width=2)
            pil.save(final_png)

            area_mm2 = compute_area_mm2(g.shape, float(self.scale_var.get()), float(self.umpix_var.get()))
            total_count = len(auto) + len(pos_rects)
            dens = (total_count/area_mm2) if area_mm2>0 else ""
            rows.append({"image": name,
                         "auto_count": len(auto),
                         "manual_pos_rects": len(pos_rects),
                         "nn_count": len(self.nn_points.get(name, [])),
                         "total_count_rule_auto_plus_pos": total_count,
                         "area_mm2": round(area_mm2,6) if area_mm2>0 else "",
                         "density_stomata_per_mm2": round(dens,2) if area_mm2>0 else "",
                         "final_overlay": final_png})
        pd.DataFrame(rows).to_csv(os.path.join(out_base, "stomata_counts_final.csv"), index=False)
        messagebox.showinfo("Export finished", f"CSV saved to:\n{os.path.join(out_base, 'stomata_counts_final.csv')}")

    # NN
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
        if not self.images: messagebox.showerror("Error","Load images first."); return
        img_dir = os.path.dirname(self.images[0]); ext = os.path.splitext(self.images[0])[1].lower() or ".jpg"
        pattern = os.path.join(img_dir, f"*{ext}")
        if not self._has_any_pos_rect(img_dir, ext):
            messagebox.showerror("No labels","Need at least one POS rectangle.\nDrag LMB to add green rects, then Save [S]."); return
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
        env = os.environ.copy()
        if self.device_var.get()=="cuda": env["PYTORCH_CUDA_ALLOC_CONF"]="expandable_segments:True"
        threading.Thread(target=self._run_subprocess, args=(cmd, "Training finished", env)).start()
        messagebox.showinfo("Training started", f"Images: {pattern}\nLabels: {img_dir}\nDevice: {self.device_var.get()}")

    def _infer_thread(self, model_path, out_dir):
        try:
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
                self.nn_heat[name] = heat  # store heat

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
        if not self.images: messagebox.showerror("Error","Load images first."); return
        model_path = filedialog.askopenfilename(title="Select model", filetypes=[("PyTorch model",".pth")])
        if not model_path: return
        out_dir = filedialog.askdirectory(title="Select output directory")
        if not out_dir: return
        threading.Thread(target=self._infer_thread, args=(model_path, out_dir)).start()
        messagebox.showinfo("Inference started", "NN inference started in background.\nResults will appear on screen and be saved to disk.")

    def nn_recompute_from_heat(self):
        if not self.nn_heat:
            messagebox.showwarning("No heatmaps", "Run Apply NN… first to compute heatmaps.")
            return
        thr = float(self.nn_thresh_var.get()); md = int(self.nn_mindist_var.get())
        for name, heat in self.nn_heat.items():
            self.nn_points[name] = extract_peaks(heat, threshold=thr, min_distance=md)
        self.render()


def hybrid_run(self):
    if not self.images:
        messagebox.showerror("Error","Load images first."); return
    # Select NN model (used inside hybrid as heat provider)
    model_path = filedialog.askopenfilename(title="Select NN model (.pth)", filetypes=[("PyTorch model",".pth")])
    if not model_path: return
    out_dir = filedialog.askdirectory(title="Select output directory")
    if not out_dir: return
    # Write filelist with currently loaded images
    filelist_path = os.path.join(out_dir, "filelist_hybrid.txt")
    try:
        with open(filelist_path, "w", encoding="utf-8") as f:
            for p in self.images: f.write(p + "\n")
    except Exception as e:
        messagebox.showerror("Error", f"Cannot write file list: {e}"); return

    cmd = [sys.executable, "stomata_hybrid_infer.py",
           "--model", model_path,
           "--filelist", filelist_path,
           "--out-dir", out_dir,
           "--scale", str(self.scale_var.get()),
           "--fusion", self.hybrid_fusion_var.get(),
           "--alpha", str(self.hybrid_alpha_var.get()),
           "--heat-thresh", str(self.hybrid_thr_var.get()),
           "--um-per-pixel", str(self.umpix_var.get() or 0.0),
           "--stoma-diameter-um", str(self.stoma_um_var.get() or 20.0)]
    if self.hybrid_tta_var.get(): cmd.append("--tta")
    ms = (self.hybrid_ms_scales_var.get() or "").strip()
    if ms: cmd += ["--ms-scales", ms]
    if self.hybrid_save_heat_var.get(): cmd.append("--save-heat")

    env = os.environ.copy()
    if self.device_var.get()=="cuda": env["PYTORCH_CUDA_ALLOC_CONF"]="expandable_segments:True"
    threading.Thread(target=self._run_subprocess, args=(cmd, "Hybrid inference finished", env)).start()
    messagebox.showinfo("Hybrid started", "Hybrid inference started in background. Results will be saved in the selected folder.")

    def _run_subprocess(self, cmd, done_message, env=None):
        try: subprocess.run(cmd, check=True, env=env)
        except subprocess.CalledProcessError as e: messagebox.showerror("Error", f"Command failed:\n{' '.join(cmd)}\n{e}")
        except Exception as e: messagebox.showerror("Error", f"{e}")
        else: messagebox.showinfo("Done", done_message)

def main(): StomataGUI().mainloop()
if __name__ == "__main__": main()
