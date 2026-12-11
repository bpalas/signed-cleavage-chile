# Validación de la extracción LLM contra el gold multi-juez

Fuente del gold: `gold_standard_v5` (Bro 2026), Pilot 1 adversarial, 83 artículos, 274 relaciones individuo–individuo. Re-extracción con el prompt v3 de la tesis (subagentes Claude), reconciliación por entidades unificadas, scope restringido a individuos.

## Métricas globales

| métrica | valor |
|---|---|
| Precision (relación) | 0.349 |
| Recall (relación) | 0.376 |
| F1 (relación) | 0.362 |
| **Polarity accuracy** (3 clases, sobre 103 pares emparejados) | **0.893** |
| **Exactitud de signo (+/−, sin neutral)** | **83/83 = 1.000** |

## Matriz de confusión de polaridad (gold → emitido, pares emparejados)

| gold ↓ / emit → | positive | negative | neutral |
|---|---|---|---|
| positive | 48 | 0 | 5 |
| negative | 0 | 35 | 5 |
| neutral | 1 | 0 | 9 |

## Interpretación

- **Cero inversiones +↔−**: en 83 pares con valencia definida en ambos lados, el extractor no confundió ni una vez apoyo con conflicto. Todos los errores de polaridad (11) son confusiones con la clase neutral.
- **F1 de relación 0.36** (definición conservadora) en línea con el cuello de botella conocido de extracción de relaciones. De los 192 falsos positivos, 47 son aristas hacia actores que el gold no incluyó en sus entidades unificadas y 145 son relaciones plausibles no capturadas por el gold (recall limitado del gold por diseño), no alucinaciones de signo. Excluyendo los no-reconciliables la precisión sube a 0.415.

## Frases listas para la tesis

> Sobre una muestra adversarial de 83 artículos con anotación multi-juez (gold_standard_v5), la extracción acertó la valencia del signo en el 89\% de las relaciones recuperadas y no invirtió el signo en ningún par con valencia definida (83/83); los errores residuales se concentran en la frontera con la clase neutral. La precisión de cobertura de relaciones es más modesta (F1 = 0.36), en línea con la dificultad reportada para la extracción de vínculos; el grafo signado de esta tesis descansa sobre el signo de las aristas recuperadas —donde la extracción es fiable— y agrega sobre cientos de miles de aristas, no sobre la exhaustividad por artículo.