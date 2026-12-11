# Data

> ⚠ El **crudo** de esta carpeta NO se versiona (ver `.gitignore`), por tamaño
> (2 GB) y por licencia de la fuente. Sí se versionan este README, el
> `MANIFEST.md` (checksums/trazabilidad) y `sample/` (subset chico para tests).
> Ver `MANIFEST.md` para la cadena de datos completa.

## Qué va acá

- **Corpus** de artículos: Event Registry, ~64.000 notas de prensa chilena
  (2014–2026), mantenido por el IMFD en BigQuery.
- **Red signada extraída:** nodos (actores políticos) y aristas con signo, peso,
  fecha y tópico.
- **Ground truth para validación externa:** partido/coalición de cada actor;
  ideal points de votaciones nominales (Convención / Congreso) cuando aplique.

## Cómo obtenerla

El crudo (`edgelist_grande_full.csv`, formato csc-2026) proviene del export del
proyecto Bro et al. / consulta BigQuery IMFD. Snapshot usado: **marzo 2026**
(SHA-256 del zip en `MANIFEST.md`). No es redistribuible públicamente por la
licencia de la fuente; solicitarlo a los autores del proyecto.

## Reproducir la cadena de datos

Lo que reproduce los resultados **no requiere el crudo**: el input canónico de
los stages 1–4 es `results/stage0_clean.parquet` (4.5 MB,
versionado).

```bash
# (a) Reproducir resultados desde el parquet versionado (sin el crudo):
cd experiments && python run.py --edges <cualquiera>  # stages 1-4 leen el parquet

# (b) Regenerar el parquet desde el crudo (stage 0), si lo tenés:
cd experiments && python run.py --edges "D:/ruta/edgelist_grande_full.csv" --force-stage 0

# (c) Correr el pipeline completo sobre el sample chico (test E2E):
cd experiments && python run.py --edges ../data/sample/edgelist_sample.csv --results-dir results_sample
```

## Convención

Subsets chicos y reproducibles para tests van en `data/sample/` (permitido
explícitamente en `.gitignore`). El de referencia se genera con
`scripts/make_sample.py` (ver `MANIFEST.md`).
