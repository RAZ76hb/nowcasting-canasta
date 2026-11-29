"""Paso 3. Capa gold: panel artículo × región × semana e índice semanal de la canasta.
Método (modelo emparejado, matched model):
 1) precio mediano semanal por tienda-variedad (variedad = producto + presentación + marca);
 2) relativo de precio de cada tienda-variedad entre la semana t y t-1 (solo pares presentes en ambas),
    lo que elimina el efecto de cambios en la muestra de tiendas;
 3) índice por artículo y región: media geométrica de los relativos (tipo Jevons), encadenado;
 4) índice de canasta tipo Laspeyres con ponderadores fijos de gasto de la canasta alimentaria urbana
    de CONEVAL (consumo g/día × precio por kg de 2018), renormalizados a los artículos con dato.
Base: primera semana = 100. Regiones: regionalización de Banco de México + Nacional."""
import numpy as np, pandas as pd
from config import *
con = conectar(); con.sql("SET threads=2")
s = f"read_parquet('{(SILVER/'qqp_canasta.parquet').as_posix()}')"
con.sql(f"""CREATE TABLE sv AS SELECT articulo, hash(variedad, nombre_comercial, municipio, estado) k, region, semana, median(precio) p
            FROM {s} GROUP BY ALL""")
q = """SELECT a.articulo, {reg} AS region, a.semana, avg(ln(a.p/b.p)) AS log_rel, count(*) AS n_pares,
       count(DISTINCT a.k) AS n_series FROM sv a JOIN sv b ON a.k = b.k AND b.semana = a.semana - INTERVAL 7 DAY
       {where} GROUP BY ALL"""
rel = pd.concat([con.sql(q.format(reg="a.region", where="WHERE a.region <> 'Sin región'")).df(),
                 con.sql(q.format(reg="'Nacional'", where="")).df()])
rel = rel[rel.n_pares >= MIN_REG_SEMANA]
semanas = sorted(con.sql("SELECT DISTINCT semana FROM sv").df().semana)
full = pd.MultiIndex.from_product([sorted(rel.articulo.unique()), sorted(rel.region.unique()), semanas], names=["articulo","region","semana"])
panel = rel.set_index(["articulo","region","semana"]).reindex(full).reset_index()
panel["dato"] = panel.log_rel.notna()
panel.loc[panel.semana == semanas[0], "log_rel"] = 0.0
panel["indice"] = 100 * np.exp(panel.groupby(["articulo","region"]).log_rel.transform(lambda z: z.fillna(0).cumsum()))
w = pd.read_csv(CONFIG/"canasta_coneval_urbana.csv"); w["gasto"] = w.consumo_g_dia/1000*w.precio_kg_2018; w["peso"] = w.gasto/w.gasto.sum()
panel = panel.merge(w[["articulo","grupo","peso"]], on="articulo")
panel.to_parquet(GOLD/"panel_articulo_region_semana.parquet", index=False)
d = panel[panel.dato & (panel.semana > semanas[0])].copy(); d["var"] = np.exp(d.log_rel)
can = d.groupby(["region","semana"]).apply(lambda g: pd.Series({"var_canasta": np.average(g["var"], weights=g.peso),
        "cobertura_peso": g.peso.sum(), "n_articulos": len(g)}), include_groups=False).reset_index()
base = pd.DataFrame({"region": can.region.unique(), "semana": semanas[0], "var_canasta": 1.0})
can = pd.concat([base, can]).sort_values(["region","semana"])
can["indice_canasta"] = 100 * can.groupby("region").var_canasta.cumprod()
can.to_parquet(GOLD/"indice_canasta_semana.parquet", index=False)
w.to_csv(REPORTS/"ponderadores_canasta.csv", index=False)
print("panel:", len(panel), "filas;", panel.dato.sum(), "con dato | semanas:", len(semanas), semanas[0], "->", semanas[-1])
print("cobertura del peso CONEVAL:", round(w[w.articulo.isin(rel.articulo.unique())].peso.sum(), 3))
nac = can[can.region == "Nacional"].set_index("semana").indice_canasta
print(nac.iloc[[0, 26, 52, 78, -1]].round(2).to_string())
