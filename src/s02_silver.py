"""Paso 2. Limpieza (capa silver), en dos etapas para no saturar la memoria:
 A) por archivo bronze: filtra la canasta CONEVAL, tipa columnas y elimina duplicados exactos/valores inválidos;
 B) sobre el conjunto filtrado: regla de error de captura (vs. mediana semanal de la variedad).
Cada regla queda en reports/bitacora_limpieza.csv (regla, filas, %, decisión, motivo)."""
import duckdb, csv, json, os, sys, time
from config import *
PARTS = SILVER / "parts"; PARTS.mkdir(exist_ok=True)
ST = REPORTS / "silver_conteos.json"
st = json.load(open(ST)) if ST.exists() else {}
T0 = time.time(); PRES = float(os.environ.get("PRESUPUESTO_S", "1e9"))
con = conectar(); con.sql("SET preserve_insertion_order=false"); con.sql("SET threads=2")
con.sql(f"CREATE TABLE mapeo AS SELECT * FROM read_csv('{(CONFIG/'mapeo_qqp.csv').as_posix()}')")
con.sql(f"CREATE TABLE reg AS SELECT * FROM read_csv('{(CONFIG/'regiones_banxico.csv').as_posix()}')")
anios = set(sys.argv[1:])
pend = [f for f in sorted(BRONZE.glob("*.parquet")) if f.name not in st and (not anios or any(a in f.name for a in anios))]
for f in pend:
    if time.time() - T0 > PRES: print("PAUSA"); sys.exit(0)
    src = f"read_parquet('{f.as_posix()}')"
    n0 = con.sql(f"SELECT count(*) FROM {src}").fetchone()[0]
    con.sql(f"""CREATE OR REPLACE TABLE m AS SELECT b.*, mp.articulo FROM {src} b
        JOIN mapeo mp ON b.producto = mp.producto_qqp AND regexp_matches(b.presentacion, mp.presentacion_regex)""")
    n1 = con.sql("SELECT count(*) FROM m").fetchone()[0]
    con.sql("""CREATE OR REPLACE TABLE d AS SELECT * FROM m
        QUALIFY row_number() OVER (PARTITION BY producto, presentacion, marca, fecha_registro, nombre_comercial, direccion, estado, precio ORDER BY articulo) = 1""")
    n2 = con.sql("SELECT count(*) FROM d").fetchone()[0]
    con.sql("""CREATE OR REPLACE TABLE t AS SELECT producto, presentacion, marca, catalogo, cadena_comercial, nombre_comercial, estado, municipio, archivo, articulo,
        TRY_CAST(replace(precio, ',', '') AS DOUBLE) AS precio,
        COALESCE(TRY_STRPTIME(fecha_registro, '%Y/%m/%d'), TRY_STRPTIME(fecha_registro, '%Y-%m-%d'), TRY_STRPTIME(fecha_registro, '%d/%m/%Y'))::DATE AS fecha
        FROM d""")
    con.sql("DELETE FROM t WHERE precio IS NULL OR precio <= 0 OR fecha IS NULL")
    n3 = con.sql("SELECT count(*) FROM t").fetchone()[0]
    con.sql(f"""COPY (SELECT t.*, date_trunc('week', fecha)::DATE AS semana, COALESCE(r.region,'Sin región') AS region,
        producto || ' | ' || presentacion || ' | ' || marca AS variedad FROM t LEFT JOIN reg r USING (estado))
        TO '{(PARTS/f.name).as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)""")
    st[f.name] = [n0, n1, n2, n3]; json.dump(st, open(ST, "w"))
    print("ok", f.name, st[f.name], f"{time.time()-T0:.0f}s", flush=True)
# Etapa B
tot = [sum(v[i] for v in st.values()) for i in range(4)]
P = f"read_parquet('{PARTS.as_posix()}/*.parquet')"
con.sql(f"CREATE TABLE med AS SELECT variedad, semana, median(precio) AS med_var FROM {P} GROUP BY ALL")
con.sql(f"""COPY (SELECT p.* EXCLUDE (region), COALESCE(r.region, 'Sin región') AS region FROM {P} p JOIN med USING (variedad, semana)
    LEFT JOIN reg r ON lower(strip_accents(p.estado)) = lower(strip_accents(r.estado))
    WHERE p.precio / med.med_var BETWEEN {1/RATIO_CAPTURA} AND {RATIO_CAPTURA})
    TO '{(SILVER/'qqp_canasta.parquet').as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)""")
n4 = con.sql(f"SELECT count(*) FROM '{(SILVER/'qqp_canasta.parquet').as_posix()}'").fetchone()[0]
pct = lambda a, b: round(100 * (a - b) / max(a, 1), 3)
log = [["Registros crudos (bronze)", tot[0], 100.0, "-", f"{len(st)} archivos quincenales"],
 ["Fuera de la canasta CONEVAL (no alimentos u otros productos)", tot[0]-tot[1], pct(tot[0], tot[1]), "Excluir", "El índice solo usa artículos de la canasta alimentaria urbana"],
 ["Duplicados exactos (mismo producto, tienda, fecha y precio)", tot[1]-tot[2], pct(tot[1], tot[2]), "Excluir", "Recargas repetidas del mismo registro"],
 ["Precio nulo, cero o fecha inválida", tot[2]-tot[3], pct(tot[2], tot[3]), "Excluir", "Valor no utilizable"],
 [f"Error de captura (precio > {RATIO_CAPTURA}x o < 1/{RATIO_CAPTURA} de la mediana semanal de su variedad)", tot[3]-n4, pct(tot[3], n4), "Excluir y marcar", "Registro aislado incompatible con el resto de tiendas; las alzas generalizadas se conservan"],
 ["Registros finales (silver)", n4, round(100*n4/max(tot[0],1), 3), "-", "Base para el índice"]]
with open(REPORTS/"bitacora_limpieza.csv", "w", newline="", encoding="utf-8") as h:
    w = csv.writer(h); w.writerow(["regla","filas","porcentaje","decision","motivo"]); w.writerows(log)
for r in log: print(r)
