
# Stomata App – Show NN (purple) with tunable threshold & min-distance

- Add rectangles: LMB (POS green), RMB (NEG red). Semi-transparent fill.
- Delete: click on rect (confirm) alebo Shift+LMB/RMB (bez potvrdenia).
- Undo/Redo: Ctrl+Z / Ctrl+Y.
- Layers: Show Auto (blue), Show NN (purple), Show POS, Show NEG.
- **NN thr** a **MinDist** v GUI → po **Apply NN…** sa dá výsledok bez re-trénovania **prepočítavať** cez *Recompute from heat*.
- Export FINAL: CSV + PNG s Auto (blue), NN (purple), POS/NEG outline.

## Quick start
```
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python app_stomata_gui.py
```
