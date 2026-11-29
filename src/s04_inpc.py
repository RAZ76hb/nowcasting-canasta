"""Paso 4. INPC quincenal (INEGI, base 2Q jul 2018): lee los tabulados descargados (componentes y objeto
del gasto), los ordena en una tabla larga y agrega el índice propio semanal a quincenas para compararlos.
Salidas: gold/inpc_quincenal.parquet y gold/comparacion_quincenal.parquet"""
import csv, pandas as pd, numpy as np
from config import *
MES = dict(Ene=1, Feb=2, Mar=3, Abr=4, May=5, Jun=6, Jul=7, Ago=8, Sep=9, Oct=10, Nov=11, Dic=12)
SERIES = {("ca56_2018a.csv", 1): "INPC general", ("ca56_2018a.csv", 4): "Subyacente: alimentos, bebidas y tabaco",
          ("ca56_2018a.csv", 11): "No subyacente: agropecuarios", ("ca56_2018a.csv", 12): "No subyacente: frutas y verduras",
          ("ca56_2018a.csv", 13): "No subyacente: pecuarios", ("ca58_2018a.csv", 2): "Alimentos, bebidas y tabaco (objeto del gasto)"}
filas = []
for (f, col), nombre in SERIES.items():
    for r in csv.reader(open(DATA / "INPC" / f, encoding="latin-1")):
        if r and len(r) > col and r[0][:1] in "12" and "Q " in r[0]:
            q, m, y = r[0].split(); y = int(y); m = MES[m]
            ini = pd.Timestamp(y, m, 1 if q == "1Q" else 16)
            try: v = float(r[col])
            except ValueError: continue
            filas.append((nombre, r[0], ini, v))
inpc = pd.DataFrame(filas, columns=["serie", "periodo", "inicio_quincena", "indice"]).sort_values(["serie", "inicio_quincena"])
inpc.to_parquet(GOLD / "inpc_quincenal.parquet", index=False)
# índice propio semanal -> quincena (según el jueves de cada semana)
can = pd.read_parquet(GOLD / "indice_canasta_semana.parquet")
can = can[can.region == "Nacional"].copy(); jue = pd.to_datetime(can.semana) + pd.Timedelta(days=3)
can["inicio_quincena"] = [pd.Timestamp(d.year, d.month, 1 if d.day <= 15 else 16) for d in jue]
q = can.groupby("inicio_quincena").indice_canasta.mean().rename("indice_propio").reset_index()
alim = inpc[inpc.serie == "Alimentos, bebidas y tabaco (objeto del gasto)"][["inicio_quincena", "indice"]].rename(columns={"indice": "inpc_alimentos"})
fyv = inpc[inpc.serie == "No subyacente: frutas y verduras"][["inicio_quincena", "indice"]].rename(columns={"indice": "inpc_frutas_verduras"})
gen = inpc[inpc.serie == "INPC general"][["inicio_quincena", "indice"]].rename(columns={"indice": "inpc_general"})
comp = q.merge(alim, on="inicio_quincena").merge(fyv, on="inicio_quincena").merge(gen, on="inicio_quincena")
comp.to_parquet(GOLD / "comparacion_quincenal.parquet", index=False)
for c in ["indice_propio", "inpc_alimentos", "inpc_general"]:
    comp["va_" + c] = 100 * (comp[c] / comp[c].shift(24) - 1)
    comp["vq_" + c] = 100 * (comp[c] / comp[c].shift(1) - 1)
print(len(comp), "quincenas", comp.inicio_quincena.min().date(), "->", comp.inicio_quincena.max().date())
print("corr niveles", round(comp.indice_propio.corr(comp.inpc_alimentos), 3),
      "| corr var. anual", round(comp.va_indice_propio.corr(comp.va_inpc_alimentos), 3),
      "| corr var. quincenal", round(comp.vq_indice_propio.corr(comp.vq_inpc_alimentos), 3))
print(comp.dropna().iloc[::6][["inicio_quincena", "va_indice_propio", "va_inpc_alimentos", "va_inpc_general"]].round(2).to_string())
