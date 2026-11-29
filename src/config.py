"""Rutas y parámetros comunes del pipeline (linaje: crudo -> bronze -> silver -> gold)."""
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]
DATA = REPO.parent / "Data"            # los datos NO se versionan (ver .gitignore)
RAR_DIR = DATA / "Profeco"           # RAR anuales del portal de datos abiertos de PROFECO
BRONZE = DATA / "bronze_qqp"
TMP = __import__("pathlib").Path("/tmp/qqp_extract")   # extracción temporal fuera de OneDrive
SILVER = DATA / "silver"
GOLD = DATA / "gold"
CONFIG = REPO / "config"
REPORTS = REPO / "reports"
FIG = REPO / "figuras"
MEM = "1500MB"            # límite de memoria de DuckDB (equipo modesto)
RATIO_CAPTURA = 10        # error de captura: > 10x o < 1/10 de la mediana semanal de la variedad
MIN_REG_SEMANA = 3        # mínimo de registros por variedad-región-semana para usar su mediana
for p in (BRONZE, SILVER, GOLD, REPORTS, FIG):
    p.mkdir(parents=True, exist_ok=True)

def conectar():
    """Conexión DuckDB con límite de memoria y temporales fuera de la carpeta sincronizada."""
    import duckdb
    c = duckdb.connect(); c.sql(f"SET memory_limit='{MEM}'"); c.sql("SET temp_directory='/tmp/duckdb_tmp'")
    c.sql("SET preserve_insertion_order=false"); return c
