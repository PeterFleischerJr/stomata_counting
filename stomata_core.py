
from dataclasses import dataclass
from typing import List, Tuple
import numpy as np
from skimage import io, color, exposure, morphology, filters, measure
from skimage.transform import rescale

@dataclass
class DetectionParams:
    scale: float = 0.5
    disk_radius: int = 6
    min_area: int = 30
    max_area: int = 400
    aspect_min: float = 1.4
    ecc_min: float = 0.6
    close_radius: int = 2
    cross_len: int = 10

def load_gray(path: str, scale: float):
    img = io.imread(path)
    if img.ndim == 3:
        g = color.rgb2gray(img)
    else:
        g = img.astype(np.float32) / 255.0
    if scale != 1.0:
        g = rescale(g, scale, anti_aliasing=True)
    g = np.clip(g, 0, 1).astype(np.float32)
    return g

def auto_detect(gray: np.ndarray, p: DetectionParams):
    eq = exposure.equalize_adapthist(gray, clip_limit=0.03)
    bth = morphology.black_tophat(eq, morphology.disk(p.disk_radius))
    thr = filters.threshold_otsu(bth)
    mask = bth > thr
    mask = morphology.remove_small_objects(mask, p.min_area)
    if p.close_radius > 0:
        mask = morphology.binary_closing(mask, morphology.disk(p.close_radius))
    lab = measure.label(mask)
    points = []
    for r in measure.regionprops(lab):
        if r.area < p.min_area or r.area > p.max_area: continue
        if r.minor_axis_length <= 0: continue
        aspect = r.major_axis_length / max(1e-6, r.minor_axis_length)
        if r.eccentricity >= p.ecc_min and aspect >= p.aspect_min:
            y, x = r.centroid
            points.append((float(x), float(y)))
    return points, lab

def gray_to_pil(gray: np.ndarray):
    from PIL import Image
    arr = (np.clip(gray, 0, 1) * 255).astype(np.uint8)
    return Image.fromarray(arr, mode='L').convert('RGB')

def draw_cross_on_pil(pil_img, x, y, L=10, color=(255,0,0), width=2):
    from PIL import ImageDraw
    d = ImageDraw.Draw(pil_img)
    d.line((x-L, y, x+L, y), fill=color, width=width)
    d.line((x, y-L, x, y+L), fill=color, width=width)

def save_all_red(gray, all_pts, out_path, cross_len=10, width=2):
    pil = gray_to_pil(gray)
    for (x,y) in all_pts:
        draw_cross_on_pil(pil, x, y, L=cross_len, color=(255,0,0), width=width)
    pil.save(out_path)

def compute_area_mm2(gray_shape, scale: float, um_per_pixel: float) -> float:
    if um_per_pixel is None or um_per_pixel <= 0:
        return 0.0
    h, w = gray_shape
    s_scaled = um_per_pixel / max(scale, 1e-9)
    area_um2 = (h * w) * (s_scaled ** 2)
    return area_um2 / 1e6
