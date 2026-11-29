"""EDA (capítulo 5). Usa SOLO el periodo de entrenamiento (ene-2022 a sep-2025); las semanas de
oct-dic 2025 se reservan como prueba del modelado. Genera figuras (figuras/eda_*.png), tablas
(reports/eda_*.csv) y un resumen de cifras (reports/eda_resumen.json)."""
import json, numpy as np, pandas as pd
from scipy import stats
from statsmodels.tsa.stattools import adfuller, kpss, ccf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from estilo import fig, guardar, COL
from config import *
CORTE = pd.Timestamp("2025-10-01")          # inicio del periodo de prueba (no se explora)
R = {}
panel = pd.read_parquet(GOLD/"panel_articulo_region_semana.parquet"); panel["semana"] = pd.to_datetime(panel.semana)
can = pd.read_parquet(GOLD/"indice_canasta_semana.parquet"); can["semana"] = pd.to_datetime(can.semana)
comp = pd.read_parquet(GOLD/"comparacion_quincenal.parquet")
panel = panel[panel.semana < CORTE]; can = can[can.semana < CORTE]; comp = comp[comp.inicio_quincena < CORTE]
nac = can[can.region == "Nacional"].set_index("semana").indice_canasta
v = np.log(nac).diff().dropna() * 100                       # variación semanal (%, log)
R["periodo_eda"] = f"{nac.index.min().date()} a {nac.index.max().date()}"; R["semanas_eda"] = len(nac)

# ---------- 1. Univariado: resumen estadístico de la variación semanal por artículo ----------
pn = panel[(panel.region == "Nacional") & panel.dato & (panel.semana > panel.semana.min())].copy()
pn["var_pct"] = pn.log_rel * 100
def resumen(x):
    return pd.Series({"n": len(x), "media": x.mean(), "mediana": x.median(), "desv_est": x.std(), "p25": x.quantile(.25),
                      "p75": x.quantile(.75), "min": x.min(), "max": x.max(), "asimetria": stats.skew(x), "curtosis": stats.kurtosis(x)})
tab = pn.groupby("articulo").var_pct.apply(resumen).unstack()
w = pn.groupby("articulo").peso.first(); tab["peso_pct"] = 100*w
tab = tab.sort_values("peso_pct", ascending=False)
tot = resumen(v); tot["peso_pct"] = 100.0; tab.loc["CANASTA (índice)"] = tot
tab.round(3).to_csv(REPORTS/"eda_resumen_articulos.csv")
R["vol_canasta_sd"] = round(v.std(), 3); R["media_sem"] = round(v.mean(), 3); R["mediana_sem"] = round(v.median(), 3)
# ---------- 2. Atípicos: precio relativo a la mediana de su variedad-semana ----------
con = conectar()
s = f"read_parquet('{(SILVER/'qqp_canasta.parquet').as_posix()}')"
q = con.sql(f"""WITH m AS (SELECT variedad, semana, median(precio) med FROM {s} WHERE semana < DATE '{CORTE.date()}' GROUP BY ALL)
 SELECT count(*) n, sum((p.precio/med > 3 OR p.precio/med < 1/3)::INT) r3, sum((p.precio/med > 5 OR p.precio/med < 1/5)::INT) r5,
        sum((p.precio/med > 10 OR p.precio/med < 0.1)::INT) r10, quantile_cont(p.precio/med, [0.001,0.01,0.5,0.99,0.999]) qs
 FROM {s} p JOIN m USING (variedad, semana)""").fetchone()
R["atipicos_registros"] = {"n": q[0], "fuera_3x": q[1], "fuera_5x": q[2], "fuera_10x": q[3], "cuantiles_ratio": [round(z, 3) for z in q[4]]}
ext = pn.loc[pn.var_pct.abs().nlargest(8).index, ["articulo", "semana", "var_pct"]]; ext.to_csv(REPORTS/"eda_variaciones_extremas.csv", index=False)
# Figura: boxplot de variación semanal por artículo (12 de mayor peso + 4 frescos volátiles)
sel = list(dict.fromkeys(list(tab.index[:12]) + ["Jitomate", "Limón", "Chile", "Cebolla", "Papa"]))[:16]
sel = [a for a in sel if a in pn.articulo.unique()]
orden = pn[pn.articulo.isin(sel)].groupby("articulo").var_pct.std().sort_values().index
f, ax = fig(6.3, 4.2)
ax.boxplot([pn[pn.articulo == a].var_pct for a in orden], vert=False, labels=orden, widths=.6, flierprops=dict(marker=".", markersize=3, markeredgecolor=COL["secundario"]),
           medianprops=dict(color=COL["secundario"]), boxprops=dict(color=COL["principal"]), whiskerprops=dict(color=COL["principal"]), capprops=dict(color=COL["principal"]))
ax.axvline(0, color=COL["gris"], lw=.8); ax.set_xlabel("Variación semanal del índice del artículo (%)")
guardar(f, "eda_01_boxplot_articulos")
# ---------- 3. Supuestos: distribución, estacionariedad, autocorrelación ----------
jb = stats.jarque_bera(v); sh = stats.shapiro(v)
def adf(x): r = adfuller(x, autolag="AIC"); return r[0], r[1]
def kp(x):
    import warnings; warnings.filterwarnings("ignore"); r = kpss(x, regression="c", nlags="auto"); return r[0], r[1]
lnI = np.log(nac)
sup = pd.DataFrame([
  ["Log índice (nivel)", "ADF (H0: raíz unitaria)", *adf(lnI)], ["Log índice (nivel)", "KPSS (H0: estacionaria)", *kp(lnI)],
  ["Variación semanal", "ADF (H0: raíz unitaria)", *adf(v)], ["Variación semanal", "KPSS (H0: estacionaria)", *kp(v)],
  ["Variación semanal", "Jarque-Bera (H0: normalidad)", jb.statistic, jb.pvalue], ["Variación semanal", "Shapiro-Wilk (H0: normalidad)", sh.statistic, sh.pvalue],
  ["Variación semanal", "Ljung-Box, 4 rezagos (H0: sin autocorrelación)", *acorr_ljungbox(v, lags=[4]).iloc[0].values],
  ["Variación semanal", "Ljung-Box, 52 rezagos (H0: sin autocorrelación)", *acorr_ljungbox(v, lags=[52]).iloc[0].values]],
  columns=["serie", "prueba", "estadistico", "p_valor"])
sup.round(4).to_csv(REPORTS/"eda_supuestos.csv", index=False); R["supuestos"] = sup.round(4).values.tolist()
f, ax = fig(6.3, 2.8, ncols=2)
ax[0].hist(v, bins=30, color=COL["claro"], edgecolor="white", density=True)
xs = np.linspace(v.min(), v.max(), 200); ax[0].plot(xs, stats.norm.pdf(xs, v.mean(), v.std()), color=COL["secundario"], lw=1.2, label="Normal teórica")
ax[0].axvline(v.median(), color=COL["principal"], ls="--", lw=1, label="Mediana"); ax[0].set_xlabel("Variación semanal de la canasta (%)"); ax[0].set_ylabel("Densidad"); ax[0].legend(fontsize=7)
stats.probplot(v, dist="norm", plot=ax[1]); ax[1].get_lines()[0].set(markersize=3, color=COL["principal"]); ax[1].get_lines()[1].set(color=COL["secundario"])
ax[1].set_title(""); ax[1].set_xlabel("Cuantiles teóricos"); ax[1].set_ylabel("Cuantiles observados")
guardar(f, "eda_02_distribucion_normalidad")
f, ax = fig(6.3, 2.6, ncols=2)
plot_acf(v, lags=26, ax=ax[0], title="", color=COL["principal"], vlines_kwargs={"colors": COL["principal"]}); ax[0].set_xlabel("Rezago (semanas)"); ax[0].set_ylabel("ACF")
plot_pacf(v, lags=26, ax=ax[1], title="", method="ywm", color=COL["principal"], vlines_kwargs={"colors": COL["principal"]}); ax[1].set_xlabel("Rezago (semanas)"); ax[1].set_ylabel("PACF")
guardar(f, "eda_03_acf_pacf")
# ---------- 4. Bivariado: índice propio vs INPC ----------
c2 = comp.copy()
for c in ["indice_propio", "inpc_alimentos", "inpc_general"]:
    c2[c + "_b"] = 100 * c2[c] / c2[c].iloc[0]
    c2["va_" + c] = 100 * (c2[c] / c2[c].shift(24) - 1); c2["vq_" + c] = 100 * (c2[c] / c2[c].shift(1) - 1)
f, ax = fig(6.3, 3.0)
ax.plot(nac.index, 100*nac/nac.iloc[0], color=COL["claro"], lw=.8, label="Índice propio (semanal)")
ax.plot(c2.inicio_quincena, c2.indice_propio_b, color=COL["principal"], lw=1.6, label="Índice propio (promedio quincenal)")
ax.plot(c2.inicio_quincena, c2.inpc_alimentos_b, color=COL["secundario"], lw=1.6, label="INPC alimentos, bebidas y tabaco")
ax.plot(c2.inicio_quincena, c2.inpc_general_b, color=COL["gris"], lw=1.2, ls="--", label="INPC general")
ax.set_ylabel("Índice (1Q ene 2022 = 100)"); ax.legend(fontsize=7, loc="upper left")
guardar(f, "eda_04_indice_vs_inpc")
d = c2.dropna(subset=["va_indice_propio", "va_inpc_alimentos"])
R["corr_niveles_pearson"] = round(c2.indice_propio.corr(c2.inpc_alimentos), 3)
R["corr_var_anual_pearson"] = round(d.va_indice_propio.corr(d.va_inpc_alimentos), 3)
R["corr_var_anual_spearman"] = round(d.va_indice_propio.corr(d.va_inpc_alimentos, method="spearman"), 3)
dq = c2.dropna(subset=["vq_indice_propio", "vq_inpc_alimentos"])
R["corr_var_quinc_pearson"] = round(dq.vq_indice_propio.corr(dq.vq_inpc_alimentos), 3)
R["corr_var_quinc_spearman"] = round(dq.vq_indice_propio.corr(dq.vq_inpc_alimentos, method="spearman"), 3)
# correlación cruzada: ¿el índice propio adelanta al INPC? (variación quincenal)
lags = range(-6, 7)
cc = [dq.vq_indice_propio.shift(k).corr(dq.vq_inpc_alimentos) for k in lags]   # k>0: el propio va k quincenas antes
R["ccf"] = dict(zip(lags, [round(z, 3) for z in cc])); R["lag_max"] = int(list(lags)[int(np.nanargmax(cc))])
f, ax = fig(6.3, 2.8, ncols=2)
ax[0].scatter(dq.vq_indice_propio, dq.vq_inpc_alimentos, s=12, color=COL["principal"], alpha=.8)
b = np.polyfit(dq.vq_indice_propio, dq.vq_inpc_alimentos, 1); xs = np.linspace(dq.vq_indice_propio.min(), dq.vq_indice_propio.max(), 50)
ax[0].plot(xs, np.polyval(b, xs), color=COL["secundario"], lw=1.2)
ax[0].set_xlabel("Índice propio, var. quincenal (%)"); ax[0].set_ylabel("INPC alimentos, var. quincenal (%)")
ax[0].text(.03, .95, f"Pearson = {R['corr_var_quinc_pearson']}\nSpearman = {R['corr_var_quinc_spearman']}", transform=ax[0].transAxes, va="top", fontsize=7)
ax[1].bar(list(lags), cc, color=[COL["secundario"] if k == R["lag_max"] else COL["principal"] for k in lags], width=.7)
ax[1].axhline(0, color=COL["gris"], lw=.8); ax[1].set_xticks(list(lags)[::2]); ax[1].set_xlabel("Desfase del índice propio (quincenas; + = se adelanta)"); ax[1].set_ylabel("Correlación")
guardar(f, "eda_05_dispersion_ccf")
# ---------- 5. Multivariado: regiones y contribuciones por grupo ----------
f, ax = fig(6.3, 3.0)
for i, rg in enumerate(["Norte", "Centro Norte", "Centro", "Sur"]):
    z = can[can.region == rg].set_index("semana").indice_canasta; ax.plot(z.index, z, lw=1.1, color=COL["serie"][i], label=rg)
ax.plot(nac.index, nac, color="black", lw=1.6, ls="--", label="Nacional"); ax.set_ylabel("Índice (1.ª sem. ene 2022 = 100)"); ax.legend(fontsize=7, ncol=5, loc="upper left")
guardar(f, "eda_06_regiones")
reg_fin = can.groupby("region").apply(lambda g: g.sort_values("semana").indice_canasta.iloc[-1], include_groups=False).round(2).to_dict(); R["indice_final_region"] = reg_fin
# participación de registros por región (composición de la muestra, posible efecto Simpson)
comp_reg = con.sql(f"SELECT year(semana) anio, region, count(*) n FROM {s} WHERE semana < DATE '{CORTE.date()}' GROUP BY ALL").df()
comp_reg["pct"] = 100 * comp_reg.n / comp_reg.groupby("anio").n.transform("sum"); comp_reg.round(2).to_csv(REPORTS/"eda_composicion_regional.csv", index=False)
R["composicion_regional"] = comp_reg.pivot(index="region", columns="anio", values="pct").round(1).to_dict()
# contribución de cada grupo de la canasta a la variación anual (dic vs dic)
pn["anio"] = pn.semana.dt.year
g = pn.groupby(["anio", "grupo", "articulo"]).agg(lr=("log_rel", "sum"), peso=("peso", "first")).reset_index()
g["contrib"] = g.peso * (np.exp(g.lr) - 1) * 100
cg = g.groupby(["anio", "grupo"]).contrib.sum().unstack().fillna(0)
top = cg.abs().sum().sort_values(ascending=False).index[:7]; cg2 = cg[top].copy(); cg2["Otros"] = cg.drop(columns=top).sum(axis=1)
cg2.round(3).to_csv(REPORTS/"eda_contribuciones_grupo.csv")
f, ax = fig(6.3, 3.2)
bottom_p = np.zeros(len(cg2)); bottom_n = np.zeros(len(cg2)); pal = COL["serie"] + [COL["gris"], COL["claro"]]
for i, col in enumerate(cg2.columns):
    vals = cg2[col].values; bt = np.where(vals >= 0, bottom_p, bottom_n)
    ax.bar([str(a) if a < 2025 else "2025 (ene-sep)" for a in cg2.index], vals, bottom=bt, color=pal[i % len(pal)], label=col, width=.6)
    bottom_p += np.where(vals >= 0, vals, 0); bottom_n += np.where(vals < 0, vals, 0)
ax.plot([str(a) if a < 2025 else "2025 (ene-sep)" for a in cg2.index], cg.sum(axis=1).values, "ko", ms=4, label="Total")
ax.set_ylabel("Contribución a la variación (pp)"); ax.legend(fontsize=6.5, ncol=3, loc="upper right"); ax.axhline(0, color=COL["gris"], lw=.8)
guardar(f, "eda_07_contribuciones")
# volatilidad frescos vs empacados (prueba de Levene)
frescos = ["Jitomate", "Limón", "Chile", "Cebolla", "Papa", "Manzana", "Naranja", "Plátano"]
a = pn[pn.articulo.isin(frescos)].var_pct; b2 = pn[~pn.articulo.isin(frescos)].var_pct
lev = stats.levene(a, b2, center="median")
R["volatilidad"] = {"sd_frescos": round(a.std(), 3), "sd_resto": round(b2.std(), 3), "levene_W": round(lev.statistic, 2), "levene_p": float(f"{lev.pvalue:.2e}")}
json.dump(R, open(REPORTS/"eda_resumen.json", "w"), ensure_ascii=False, indent=1, default=str)
print(json.dumps(R, ensure_ascii=False, indent=1, default=str)[:4000])
