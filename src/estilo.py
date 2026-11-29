"""Plantilla común de gráficas (mismo estilo en EDA y modelado). Uso:
    from estilo import fig, guardar, COL
    f, ax = fig(); ax.plot(...); guardar(f, 'nombre')  -> figuras/nombre.png (200 dpi)"""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import FIG
COL = {"principal": "#1F4E79", "secundario": "#C55A11", "gris": "#7F7F7F", "claro": "#9DC3E6",
       "serie": ["#1F4E79", "#C55A11", "#548235", "#7030A0", "#BF9000", "#2E75B6"]}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": .3,
    "legend.frameon": False, "figure.dpi": 100})
def fig(ancho=6.3, alto=3.2, **kw):
    return plt.subplots(figsize=(ancho, alto), **kw)
def guardar(f, nombre):
    f.tight_layout(); f.savefig(FIG / f"{nombre}.png", dpi=200); plt.close(f)
