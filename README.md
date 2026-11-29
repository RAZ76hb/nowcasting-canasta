# Nowcasting de la inflación de la canasta básica en México

Trabajo Final del Seminario de Innovación en Análisis y Visualización de Datos (UNIR) — Equipo 1043-B.

Sistema de *nowcasting* que construye un **índice semanal del costo de la canasta alimentaria** con microprecios de PROFECO
(«Quién es Quién en los Precios», QQP) y lo valida contra el componente de alimentos del INPC (INEGI).

## Flujo de datos (linaje)

| Capa | Ubicación | Qué contiene | Script |
|---|---|---|---|
| Crudo | `Data/QQP/*.csv` | CSV quincenales de QQP tal como se descargan (nunca se editan a mano) | — |
| Bronze | `Data/bronze/*.parquet` | Un Parquet por archivo, mismos valores, columnas normalizadas | `src/s01_ingesta_bronze.py` |
| Silver | `Data/silver/qqp_canasta.parquet` | Artículos de la canasta CONEVAL, tipados y limpios | `src/s02_silver.py` |
| Gold | `Data/gold/*.parquet` | Panel artículo × región × semana e índice de la canasta | `src/s03_gold.py` |

Reportes generados: `reports/esquema_archivos.csv` (verificación de esquema por archivo),
`reports/bitacora_limpieza.csv` (regla, filas afectadas, decisión y motivo) y `reports/ponderadores_canasta.csv`.

## Método del índice
1. Precio mediano por variedad (producto + presentación + marca), región y semana (mínimo 3 registros).
2. Índice por artículo encadenado tipo Jevons: media geométrica de los relativos de las variedades presentes en *t* y *t−1*.
3. Índice de la canasta tipo Laspeyres con ponderadores fijos de gasto de la canasta alimentaria urbana de CONEVAL
   (consumo en g/día × precio por kg de 2018). Base: primera semana del periodo = 100.
4. Regiones: regionalización de Banco de México (Norte, Centro Norte, Centro, Sur) y total Nacional.

## Configuración
- `config/canasta_coneval_urbana.csv`: artículos y consumo de la canasta alimentaria urbana (CONEVAL, *Construcción de las líneas de pobreza por ingresos*, Cuadro 11).
- `config/mapeo_qqp.csv`: correspondencia artículo CONEVAL → producto y presentaciones de QQP.
- `config/regiones_banxico.csv`: entidad federativa → región.

## Reproducir
```bash
pip install -r requirements.txt
cd src && python run_pipeline.py
```
Los datos no se versionan (pesan varios GB); se descargan del portal de datos abiertos (datos.gob.mx) y del INEGI.
