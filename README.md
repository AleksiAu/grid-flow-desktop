# 2D Grid Flow Desktop

Interactive desktop application for visualising and editing DC power flow in a distribution or transmission network. Built with PySide6 and NumPy.

---

## Features

- **IEC-inspired node symbols** – generator (○), substation (□), consumer (▽), connection point (◇)
- **Live DC power flow** – internal nodal B-θ solver; optional PyPSA LPF engine
- **Interactive editing** – drag nodes, add/delete nodes and lines, toggle separators
- **Connection-point dispatch** – pro-rata capacity allocation per network island
- **Visual load attachment** – consumers can attach load to a parent station (visual-only lines excluded from solve)
- **JSON save/load** – versioned model format
- **Zoom-to-fit** – Ctrl+0 or button; middle-mouse pan; scroll-wheel zoom

---

## Project structure

```
grid-flow-desktop/
├── main.py                 # Entry point
├── requirements.txt
├── .gitignore
└── grid_flow/
    ├── __init__.py
    ├── constants.py        # All numeric/visual constants and small helpers
    ├── model.py            # Data model: defaults, sanitize, topology, dispatch
    ├── solver.py           # DC flow solvers (internal + PyPSA), stats factory
    ├── graphics.py         # NodeItem, LineItem, GridView  (Qt signals, no app ref)
    └── window.py           # GridDesktopWindow: UI + signal wiring + controller
```

### Architecture decisions

| Concern | Where |
|---|---|
| Data validation | `model.sanitize()` |
| Topology / connectivity | `model.build_topology()` |
| Power flow math | `solver.run_internal_dc()` / `solver.run_pypsa_lpf()` |
| Graphics items | `graphics.NodeItem`, `graphics.LineItem` |
| Canvas events | `graphics.GridView` emits signals; no mode logic inside |
| Mode routing, UI, I/O | `window.GridDesktopWindow` |

`NodeItem` inherits from `QGraphicsObject` and emits `moved`, `drag_started`, `drag_ended` signals instead of holding a back-reference to the main window. `GridView` emits `node_clicked`, `line_clicked`, `canvas_clicked` signals for the same reason.

---

## Installation

```bash
# Clone
git clone https://github.com/AleksiAu/grid-flow-desktop.git
cd grid-flow-desktop

# Create virtual environment (recommended)
python -m venv .venv
.venv\Scripts\activate      # Windows
# source .venv/bin/activate  # Linux / macOS

# Install dependencies
pip install -r requirements.txt

# Optional: PyPSA engine
pip install pypsa
```

---

## Running

```bash
python main.py
```

---

## Keyboard shortcuts

| Key | Action |
|---|---|
| Ctrl+0 | Zoom to fit all nodes |
| Scroll wheel | Zoom in / out |
| Middle mouse drag | Pan canvas |

---

## Solver notes

The **Internal DC** solver builds the nodal susceptance matrix B and solves B·θ = P per connected component using `numpy.linalg.solve`. The slack node absorbs generation/load mismatch per island.

The optional **PyPSA LPF** engine delegates to PyPSA's linear power flow and falls back to the internal solver on failure.

Connection points are dispatched pro-rata across their free capacity before the main solve runs.

---

## License

MIT
