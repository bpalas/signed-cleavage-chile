# gold_standard — validación humana de la extracción LLM

Mide si el signo que asignó `gpt-4.1-mini` a cada relación coincide con el
juicio de un humano que lee el mismo texto. Es la cota de error de la **Capa 1**
(extracción) sobre la que descansan todas las métricas de la tesis.

## Flujo (3 pasos)

Los scripts viven en `scripts/validation/` y escriben/leen en esta carpeta.
Correr desde la raíz del repo:

```bash
# 1. Generar la planilla de codificación (muestra estratificada del crudo)
python scripts/validation/make_validation_sample.py --raw "data/raw/edgelist_grande_full.csv"
#    -> gold_standard/validation_sample.xlsx   (240 aristas: confianza × signo × 40)

# 2. CODIFICAR A MANO (la parte humana, irremplazable)
#    Abrí validation_sample.xlsx, hoja "codificar". Para cada fila, leé la
#    evidencia + el contexto del artículo y marcá en la columna `signo_humano`:
#      positive | negative | neutral | no_relacion
#    NO mires lo que puso el LLM (está en una hoja oculta a propósito).
#    Ideal: 2 personas codifican por separado -> dos archivos.

# 3. Calcular métricas
python scripts/validation/compute_validation_metrics.py --annotated gold_standard/validation_sample.xlsx
#    con dos anotadores (para el kappa inter-anotador):
python scripts/validation/compute_validation_metrics.py --annotated ana1.xlsx --annotated2 ana2.xlsx
```

## Qué produce el paso 3
- **Accuracy del signo** (LLM vs humano) con IC95 de Wilson.
- **Cohen's κ** LLM↔humano y, si hay 2 anotadores, **κ inter-anotador**
  (confiabilidad de la tarea: κ>0.6 sustancial, >0.8 casi perfecto).
- **Matriz de confusión** (¿el LLM confunde + con −? ¿sesga a negativo?).
- **Accuracy por nivel de confianza** (justifica usar solo `alta`+`media`).
- **Tasa de falsos positivos** (aristas que el humano marca SIN relación).
- Una **frase lista** para pegar en Cap. 4 / Cap. 8.

## Decisiones de diseño (para defender en la tesis)
- **Estratificado** por confianza (`alta`/`media`) × signo (`+`/`−`/`neutral`),
  no aleatorio puro: permite reportar precisión por estrato y detectar sesgo.
- **Anotación ciega**: el anotador ve la `evidencia` (cita textual objetiva) y
  el inicio del artículo, NO la `descripcion` ni el `sentiment` del LLM (ambos
  van en la hoja oculta), para no anclar.
- **`no_relacion`** como opción: captura los falsos positivos del extractor.
- `seed=42`, muestreo reproducible.

## Limitación honesta
Si codifica **un solo** anotador (el autor), no hay κ inter-anotador y existe
sesgo (no es ciego al objetivo de la tesis). Reportarlo. Un segundo codificador
independiente —aunque sea sobre un subconjunto— fortalece mucho el resultado.

> El crudo (2 GB, licencia IMFD) no se versiona; la planilla generada
> (`validation_sample.xlsx`) tampoco entra a git por defecto — contiene texto
> del corpus. Versioná solo las planillas **anotadas** si querés trazabilidad.
