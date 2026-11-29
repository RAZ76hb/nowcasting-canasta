"""Verificación rápida de la historia completa (2015-2025) sin convertirla: para cada CSV quincenal de
cada RAR anual registra si existe, su encabezado (esquema), número de filas y fechas del primer y
último registro. Resultado: reports/verificacion_historica.csv"""
import csv, sys, time, os, io
from unrar.cffi import rarfile
from config import *
rep = REPORTS / "verificacion_historica.csv"
hechos = {r["archivo"]: r for r in csv.DictReader(open(rep, encoding="utf-8"))} if rep.exists() else {}
T0 = time.time(); PRES = float(os.environ.get("PRESUPUESTO_S", "1e9"))
CAMPOS = ["anio","archivo","bytes","filas","n_columnas","columnas","esquema_igual_2025","primera_fecha","ultima_fecha"]
REF = "producto|presentacion|marca|categoria|catalogo|precio|fecha_registro|cadena_comercial|giro|nombre_comercial|direccion|estado|municipio|latitud|longitud"
for y in sys.argv[1:] or sorted(p.stem for p in RAR_DIR.glob("*.rar")):
    rf = rarfile.RarFile(str(RAR_DIR / f"{y}.rar"))
    for info in rf.infolist():
        name = info.filename.split("/")[-1]
        if not name.lower().endswith(".csv") or name in hechos: continue
        if time.time() - T0 > PRES: print("PAUSA"); break
        raw = rf.read(info)
        n = raw.count(b"\n"); a = raw[:raw.index(b"\n", 2000)]; b = raw.rstrip()[-1500:]
        dec = lambda z: z.decode("utf-8-sig", "replace")
        lines = dec(a).splitlines()[:2] + [dec(b).splitlines()[-1]]
        head = [c.strip().lower() for c in next(csv.reader([lines[0]]))]
        fi = head.index("fecha_registro") if "fecha_registro" in head else None
        def fecha(l):
            try: return next(csv.reader([l]))[fi]
            except Exception: return ""
        hechos[name] = dict(anio=y, archivo=name, bytes=info.file_size, filas=n-1 if raw.endswith(b"\n") else n, n_columnas=len(head), columnas="|".join(head),
            esquema_igual_2025=("|".join(head) == REF), primera_fecha=fecha(lines[1]) if fi is not None else "", ultima_fecha=fecha(lines[-1]) if fi is not None else "")
        print(y, name, n, flush=True)
    else:
        continue
    break
with open(rep, "w", newline="", encoding="utf-8") as h:
    w = csv.DictWriter(h, fieldnames=CAMPOS); w.writeheader(); w.writerows(sorted(hechos.values(), key=lambda r: (r["anio"], r["archivo"])))
