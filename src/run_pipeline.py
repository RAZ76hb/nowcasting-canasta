"""Ejecuta el pipeline completo en orden (reproducible): python run_pipeline.py"""
import runpy
for paso in ("s01_ingesta_bronze", "s02_silver", "s03_gold"):
    print(f"== {paso}"); runpy.run_module(paso, run_name="__main__")
