"""Paso 1. Ingesta: extrae cada CSV quincenal de los RAR anuales de PROFECO (uno a la vez, en una
carpeta temporal), lo convierte a Parquet sin modificar valores (capa bronze) y borra el temporal.
Genera reports/esquema_archivos.csv para verificar existencia, esquema y cobertura de cada archivo."""
import duckdb, csv, sys, shutil, time
from unrar.cffi import rarfile
from config import *
TMP.mkdir(parents=True, exist_ok=True)
con = conectar(); con.sql("SET preserve_insertion_order=false"); con.sql("SET threads=2")
rep = REPORTS / "esquema_archivos.csv"
hechos = {}
if rep.exists():
    for row in csv.DictReader(open(rep, encoding="utf-8")): hechos[row["archivo"]] = row
import os
PRESUPUESTO = float(os.environ.get("PRESUPUESTO_S", "1e9")); T_INI = time.time()
anios = sys.argv[1:] or sorted(p.stem for p in RAR_DIR.glob("*.rar"))
for y in anios:
    rf = rarfile.RarFile(str(RAR_DIR / f"{y}.rar"))
    for info in rf.infolist():
        if not info.filename.lower().endswith(".csv"): continue
        name = info.filename.split("/")[-1]; out = BRONZE / (name[:-4] + ".parquet")
        if out.exists() and name in hechos and hechos[name]["estado"] == "ok": continue
        if time.time() - T_INI > PRESUPUESTO: print("PAUSA (presupuesto de tiempo)"); sys.exit(0)
        t0 = time.time(); tmp = TMP / name
        with open(tmp, "wb") as h: h.write(rf.read(info))
        try:
            for enc in ("utf-8", "latin-1"):
                try:
                    rel = con.sql(f"SELECT * FROM read_csv('{tmp.as_posix()}', all_varchar=true, sample_size=-1, encoding='{enc}')"); break
                except Exception as e: err = e
            else: raise err
            cols = [c.lower().strip().lstrip('﻿') for c in rel.columns]
            sel = ", ".join(f'"{c}" AS "{n}"' for c, n in zip(rel.columns, cols))
            con.sql(f"COPY (SELECT {sel}, '{name}' AS archivo FROM rel) TO '{out.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)")
            fcol = next((c for c in cols if "fecha" in c), cols[0])
            q = con.sql(f"SELECT count(*), min(\"{fcol}\"), max(\"{fcol}\"), count(DISTINCT estado), count(DISTINCT producto) FROM '{out.as_posix()}'").fetchone()
            hechos[name] = dict(zip(["archivo","anio","encoding","n_columnas","columnas","filas","fecha_min","fecha_max","n_estados","n_productos","bytes_csv","bytes_parquet","estado"],
                [name, y, enc, len(cols), "|".join(cols), *q, info.file_size, out.stat().st_size, "ok"]))
            print(f"ok {name} {q[0]:,} filas {time.time()-t0:.0f}s", flush=True)
        except Exception as e:
            hechos[name] = {"archivo": name, "anio": y, "estado": f"ERROR: {e}"[:200]}; print("ERROR", name, e, flush=True)
        finally:
            tmp.unlink(missing_ok=True)
        with open(rep, "w", newline="", encoding="utf-8") as h:
            w = csv.DictWriter(h, fieldnames=["archivo","anio","encoding","n_columnas","columnas","filas","fecha_min","fecha_max","n_estados","n_productos","bytes_csv","bytes_parquet","estado"])
            w.writeheader(); w.writerows(sorted(hechos.values(), key=lambda r: r["archivo"]))
