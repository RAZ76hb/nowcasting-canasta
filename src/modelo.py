"""Modelado (capítulo 6). Objetivo: pronosticar el índice semanal nacional de la canasta a h = 1 y 4 semanas.
Validación walk-forward con origen expansivo sobre las 52 semanas de 2025 (prueba fuera de muestra), sin
usar información posterior a cada origen. Modelos: ingenuo (paseo aleatorio), ingenuo estacional (52 sem.),
ARIMA con términos de Fourier (estacionalidad anual) y LightGBM global sobre el panel artículo × región.
Salidas: reports/modelo_*.csv, figuras/mod_*.png, reports/modelo_resumen.json"""
import json, warnings, numpy as np, pandas as pd, lightgbm as lgb
from statsmodels.tsa.statespace.sarimax import SARIMAX
from scipy import stats
from estilo import fig, guardar, COL
from config import *
warnings.filterwarnings("ignore")
INI_PRUEBA = pd.Timestamp("2025-01-06"); HS = (1, 4); RE = 4          # reentrenar LightGBM cada 4 semanas
panel = pd.read_parquet(GOLD/"panel_articulo_region_semana.parquet"); panel["semana"] = pd.to_datetime(panel.semana)
can = pd.read_parquet(GOLD/"indice_canasta_semana.parquet"); can["semana"] = pd.to_datetime(can.semana)
y = np.log(can[can.region == "Nacional"].set_index("semana").indice_canasta).asfreq("W-MON")
semanas = y.index; origenes = [t for t in semanas if t >= INI_PRUEBA - pd.Timedelta(weeks=1)]
R = {"n_semanas": len(y), "origenes": len(origenes)}

def fourier(idx, K=2):
    t = np.arange(len(idx)) if not isinstance(idx, np.ndarray) else idx
    return np.column_stack([f(2*np.pi*k*t/52.18) for k in range(1, K+1) for f in (np.sin, np.cos)])

# ---------- features del panel para LightGBM ----------
P = panel[panel.region != "Nacional"].sort_values(["articulo","region","semana"]).copy()
P["lr"] = P.log_rel.fillna(0) * 100
g = P.groupby(["articulo","region"]).lr
for L in (1, 2, 3, 4, 8, 13, 26, 52): P[f"lag{L}"] = g.shift(L - 1)       # lag1 = variación de la semana t (ya observada)
P["media4"] = g.transform(lambda z: z.rolling(4).mean()); P["media13"] = g.transform(lambda z: z.rolling(13).mean())
P["sd13"] = g.transform(lambda z: z.rolling(13).std())
woy = P.semana.dt.isocalendar().week.astype(int); P["sen"] = np.sin(2*np.pi*woy/52); P["cos"] = np.cos(2*np.pi*woy/52)
for c in ("articulo","region","grupo"): P[c+"_c"] = P[c].astype("category")
for h in HS: P[f"y{h}"] = g.transform(lambda z: z[::-1].rolling(h).sum()[::-1].shift(-1))   # variación acumulada t+1..t+h
FEAT = [f"lag{L}" for L in (1,2,3,4,8,13,26,52)] + ["media4","media13","sd13","sen","cos","articulo_c","region_c","grupo_c"]
PESO = panel.groupby("articulo").peso.first()
# panel nacional para agregar predicciones (mismas features, región 'Nacional' no entra al entrenamiento)
N = panel[panel.region == "Nacional"].sort_values(["articulo","semana"]).copy(); N["lr"] = N.log_rel.fillna(0)*100
gn = N.groupby("articulo").lr
for L in (1, 2, 3, 4, 8, 13, 26, 52): N[f"lag{L}"] = gn.shift(L - 1)
N["media4"] = gn.transform(lambda z: z.rolling(4).mean()); N["media13"] = gn.transform(lambda z: z.rolling(13).mean()); N["sd13"] = gn.transform(lambda z: z.rolling(13).std())
woy = N.semana.dt.isocalendar().week.astype(int); N["sen"] = np.sin(2*np.pi*woy/52); N["cos"] = np.cos(2*np.pi*woy/52)
N["articulo_c"] = pd.Categorical(N.articulo, categories=P.articulo_c.cat.categories); N["grupo_c"] = pd.Categorical(N.grupo, categories=P.grupo_c.cat.categories)
N["region_c"] = pd.Categorical(["Centro"]*len(N), categories=P.region_c.cat.categories)   # se usa la región más representativa
PARAMS = dict(objective="l1", learning_rate=0.03, num_leaves=15, min_data_in_leaf=40, feature_fraction=0.8, bagging_fraction=0.8,
              bagging_freq=1, lambda_l2=1.0, n_estimators=300, verbose=-1, seed=7)

def lgb_pred(t0, h, feats=FEAT, ventana=None, params=PARAMS, modelos={}):
    """Pronóstico de log-índice nacional en t0+h agregando el pronóstico por artículo con pesos CONEVAL."""
    clave = (h, tuple(feats), ventana, tuple(sorted(params.items())), t0 - pd.Timedelta(weeks=((t0 - INI_PRUEBA).days // 7) % RE))
    if clave not in modelos:
        tr = P[(P.semana <= clave[-1] - pd.Timedelta(weeks=h)) & P[f"y{h}"].notna()]
        if ventana: tr = tr[tr.semana > clave[-1] - pd.Timedelta(weeks=ventana)]
        modelos[clave] = lgb.LGBMRegressor(**params).fit(tr[feats], tr[f"y{h}"])
    x = N[N.semana == t0]
    pr = modelos[clave].predict(x[feats]) / 100
    w = PESO.reindex(x.articulo).values
    return y[t0] + np.log(np.average(np.exp(pr), weights=w)), modelos[clave]

_ar = {}
def arima_pred(t0, h):
    if t0 not in _ar:
        yt = y[:t0]; X = fourier(np.arange(len(yt)))
        m = SARIMAX(yt.values, order=(1, 1, 1), trend="c", exog=X).fit(disp=False, maxiter=50)
        _ar[t0] = m.forecast(max(HS), exog=fourier(np.arange(len(yt), len(yt) + max(HS))))
    return _ar[t0][h - 1]

import sys, os
ETAPA = sys.argv[1] if len(sys.argv) > 1 else "todo"
if ETAPA in ("todo", "base"):
  filas = []
  for t0 in origenes:
      for h in HS:
          tt = t0 + pd.Timedelta(weeks=h)
          if tt not in y.index: continue
          real = y[tt]
          pr = {"Ingenuo": y[t0], "Ingenuo estacional": y[t0] + (y[tt - pd.Timedelta(weeks=52)] - y[t0 - pd.Timedelta(weeks=52)]),
                "ARIMA + Fourier": arima_pred(t0, h), "LightGBM (panel)": lgb_pred(t0, h)[0]}
          for k, v in pr.items(): filas.append(dict(origen=t0, h=h, objetivo=tt, modelo=k, real=real, pred=v))
  F = pd.DataFrame(filas)
  F["err_idx"] = np.exp(F.pred) - np.exp(F.real)          # error en puntos de índice
  F["err_pct"] = 100*(np.exp(F.pred - F.real) - 1)                 # error porcentual
  F.to_csv(REPORTS/"modelo_pronosticos.csv", index=False)
  def met(d): return pd.Series({"n": len(d), "MAE": d.err_idx.abs().mean(), "RMSE": np.sqrt((d.err_idx**2).mean()),
                                 "MAPE_%": d.err_pct.abs().mean(), "Sesgo": d.err_idx.mean()})
  M = F.groupby(["h","modelo"]).apply(met, include_groups=False).reset_index()
  base = M[M.modelo == "Ingenuo"].set_index("h").MAE
  M["mejora_MAE_vs_ingenuo_%"] = M.apply(lambda r: 100*(1 - r.MAE/base[r.h]), axis=1)
  M.round(4).to_csv(REPORTS/"modelo_metricas.csv", index=False); R["metricas"] = M.round(4).to_dict("records")
  # Diebold-Mariano (pérdida absoluta) mejor modelo vs ingenuo, con varianza HAC simple
  def dm(a, b, h):
      d = a.abs().values - b.abs().values; n = len(d); g0 = np.var(d, ddof=0)
      gk = sum(2*np.cov(d[k:], d[:-k], ddof=0)[0, 1] for k in range(1, h)) if h > 1 else 0
      s = (d.mean() / np.sqrt((g0 + gk)/n)); return s, 2*(1 - stats.norm.cdf(abs(s)))
  R["diebold_mariano"] = {}
  for h in HS:
      sub = F[F.h == h].pivot(index="origen", columns="modelo", values="err_idx")
      for m in ["Ingenuo estacional", "ARIMA + Fourier", "LightGBM (panel)"]:
          R["diebold_mariano"][f"h{h}_{m}"] = [round(z, 4) for z in dm(sub[m], sub["Ingenuo"], h)]
  json.dump(R, open(REPORTS/"modelo_resumen.json", "w"), ensure_ascii=False, indent=1, default=str); print(M.round(3).to_string()); print(R["diebold_mariano"])
if ETAPA in ("todo", "sens", "fig"):
  R = json.load(open(REPORTS/"modelo_resumen.json"))
  # ---------- sensibilidad (LightGBM, h=4) ----------
  if ETAPA == "fig":
    S = pd.read_csv(REPORTS/"modelo_sensibilidad.csv")
  sens = []
  def eval_lgb(nombre, **kw):
      e = []
      for t0 in origenes:
          tt = t0 + pd.Timedelta(weeks=4)
          if tt in y.index: e.append(np.exp(lgb_pred(t0, 4, **kw)[0]) - np.exp(y[tt]))
      e = np.array(e); sens.append(dict(escenario=nombre, MAE=np.abs(e).mean(), RMSE=np.sqrt((e**2).mean()), Sesgo=e.mean()))
  if ETAPA != "fig": eval_lgb("Base (todas las variables, ventana completa)")
  if ETAPA != "fig": eval_lgb("Sin rezagos de 26 y 52 semanas", feats=[f for f in FEAT if f not in ("lag26", "lag52")])
  if ETAPA != "fig": eval_lgb("Sin variables de calendario", feats=[f for f in FEAT if f not in ("sen", "cos")])
  if ETAPA != "fig": eval_lgb("Solo rezagos cortos (1-4) y artículo", feats=["lag1","lag2","lag3","lag4","articulo_c"])
  if ETAPA != "fig": eval_lgb("Ventana de entrenamiento de 104 semanas", ventana=104)
  if ETAPA != "fig": eval_lgb("Árboles más complejos (63 hojas)", params={**PARAMS, "num_leaves": 63, "min_data_in_leaf": 10})
  if ETAPA != "fig": S = pd.DataFrame(sens); S["cambio_MAE_%"] = 100*(S.MAE/S.MAE.iloc[0] - 1); S.round(4).to_csv(REPORTS/"modelo_sensibilidad.csv", index=False)
  R["sensibilidad"] = S.round(4).to_dict("records")
  # ---------- interpretación: SHAP (pred_contrib) del último modelo h=4 ----------
  _, mdl = lgb_pred(origenes[-5], 4)
  x = N[N.semana <= origenes[-5]].dropna(subset=["lag52"]).tail(3000)
  sh = mdl.predict(x[FEAT], pred_contrib=True)[:, :-1]
  imp = pd.Series(np.abs(sh).mean(0), index=FEAT).sort_values(); imp.round(4).to_csv(REPORTS/"modelo_importancia_shap.csv")
  f, ax = fig(6.3, 3.0); ax.barh([i.replace("_c", "") for i in imp.index], imp.values, color=COL["principal"]); ax.set_xlabel("Importancia media |SHAP| (pp de variación a 4 semanas)")
  guardar(f, "mod_02_importancia_shap")
  F = pd.read_csv(REPORTS/"modelo_pronosticos.csv", parse_dates=["origen","objetivo"]); M = pd.read_csv(REPORTS/"modelo_metricas.csv")
  # ---------- figura de pronósticos ----------
  f, axs = fig(6.3, 3.6, nrows=2, sharex=True)
  for ax, h in zip(axs, HS):
      d = F[F.h == h]; real = d[d.modelo == "Ingenuo"].set_index("objetivo").real
      ax.plot(real.index, np.exp(real), color="black", lw=1.6, label="Observado")
      for i, m in enumerate(["Ingenuo", "ARIMA + Fourier", "LightGBM (panel)"]):
          z = d[d.modelo == m].set_index("objetivo").pred; ax.plot(z.index, np.exp(z), lw=1.1, color=[COL["gris"], COL["secundario"], COL["principal"]][i], ls=["--","-","-"][i], label=m)
      ax.set_ylabel(f"Índice (h = {h} sem.)")
  axs[0].legend(fontsize=7, ncol=4, loc="upper left"); guardar(f, "mod_01_pronosticos")
  json.dump(R, open(REPORTS/"modelo_resumen.json", "w"), ensure_ascii=False, indent=1, default=str)
  print(M.round(3).to_string()); print(S.round(3).to_string()); print(R["diebold_mariano"]); print(imp.round(3).tail(6))
