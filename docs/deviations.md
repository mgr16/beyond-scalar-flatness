# Deviations

> **Nota sobre los commits citados.** Los identificadores de commit de este documento (`fa6231f`) se
> refieren al repositorio de desarrollo del proyecto, que no es público. Ninguno tiene un árbol de
> código idéntico al publicado. La procedencia del código publicado se verifica por huella de git
> (tree hash) de las rutas ejecutables; ver `artifacts/registry/approved_code_trees.json`.

Toda diferencia entre el plan canónico y la ejecución se registra aquí, incluso cuando sea una
resolución legítima de una ambigüedad. Este registro es append-only.

## DEV-001 — Ubicación de los archivos de proyecto de uv

- **Fecha (UTC):** 2026-07-17
- **Fase / ticket:** P0 / T00
- **Clasificación:** operativa
- **Estado:** aceptada
- **Decisión relacionada:** DEC-001

### Especificación

La figura de §7.2 muestra `environment/` con el comentario `uv.lock, pyproject.toml, captura de
entorno por run`, aunque T00 y `repo_root: "."` tratan el directorio actual como proyecto.

### Ejecución observada

Los archivos de proyecto se ubican en la raíz y `environment/` se usa para capturas por run.
El `uv.lock` resuelto se versiona junto a `pyproject.toml`.

### Causa y alcance

La resolución nativa de rutas de `uv` y del backend de build requiere una raíz única. Solo cambia
la ubicación física del tooling; no cambia ninguna definición científica.

### Impacto científico y de reproducibilidad

Impacto científico nulo. La reproducibilidad mejora al eliminar flags implícitos y conservar el
grafo resuelto junto a la definición del proyecto.

### Resolución y validación

DEC-001 fija la convención. T28 deberá verificar `uv sync --frozen` contra el lock ya resuelto.

### Archivos

- `pyproject.toml`
- `uv.lock`
- `environment/README.md`

## DEV-002 — Covertype carece de test oficial

- **Fecha (UTC):** 2026-07-17
- **Fase / ticket:** P0 / T02
- **Clasificación:** metodológica menor
- **Estado:** aceptada
- **Decisión relacionada:** DEC-003

### Especificación

FROZEN-09 describe un `test oficial` separado del `train_pool`; Covertype no proporciona esa
partición de origen.

### Ejecución observada

Antes de cualquier split training-side se reserva un 20 % estratificado y seeded de la población
como test sellado; el 80 % restante se trata como `train_pool`.

### Causa y alcance

La ausencia de una partición oficial requiere materializar una única separación reproducible.
Solo afecta al estrato Covertype y queda fijada antes de producir runs.

### Impacto científico y de reproducibilidad

No cambia outcomes ni estimandos. Define la población tabular necesaria para calcularlos y evita
que el test participe en configuración, probes o entrenamiento.

### Resolución y validación

DEC-003 fija el método, la fracción y la semilla; `docs/split_hashes.md` conserva el hash de la
partición training-side resultante.

### Archivos

- `src/data/covertype.py`
- `docs/split_hashes.md`

## DEV-003 — Aproximación acotada del smECE para n > 4.096

- **Fecha (UTC):** 2026-07-17
- **Fase / ticket:** P1 / T16
- **Clasificación:** metodológica menor
- **Estado:** aceptada
- **Decisión relacionada:** DEC-007

### Especificación

FROZEN-07 incluye smECE como outcome secundario, sin congelar un algoritmo numérico. La primera
implementación evaluaba exactamente el kernel gaussiano entre cada par de ejemplos.

### Ejecución observada

Para poblaciones de más de 4.096 ejemplos, las sumas kernel se aproximan sobre 512 bins uniformes
deterministas ponderados por todos los ejemplos. Hasta ese umbral se conserva la ruta exacta.

### Causa y alcance

La matriz exacta de 50.000 × 50.000 es incompatible con la memoria y el throughput del piloto.
Solo afecta smECE; no cambia ECE-15, los outcomes primarios, splits, modelos ni ejemplos.

### Impacto científico y de reproducibilidad

Es una aproximación documentada de un endpoint secundario. El método es determinista y está
fijado antes de outcomes, por lo que no introduce selección ni leakage.

### Resolución y validación

DEC-007 fija umbral y tamaño de rejilla. El error absoluto medido contra la ruta exacta en datos
sintéticos es < 0.002 y hay tests separados de precisión, rango y ruta de gran n.

### Archivos

- `src/evaluation/outcomes.py`
- `tests/unit/test_pilot.py`
- `docs/decision_log.md`

## DEV-004 — Probe canónico materializado por run

- **Fecha (UTC):** 2026-07-18
- **Fase / ticket:** P1 / T16
- **Clasificación:** metodológica menor
- **Estado:** aceptada
- **Decisión relacionada:** auditoría del 2026-07-18 (`docs/audits/AUDIT-2026-07-18-fa6231f.md`)

### Especificación

FROZEN-03 fija "1024 inputs held-out" sin precisar si el subconjunto del pool de 2048 es global
o por run.

### Ejecución observada

`select_probe_indices` muestrea 1024 del pool con seed derivada por run; cada run tiene su probe,
siempre dentro del pool sellado y sin etiquetas.

### Impacto científico y de reproducibilidad

Sin sesgo; añade varianza de muestreo de probe no capturada por el ICC de bancos (los replicates
comparten probe). Debe declararse como limitación en el paper (§9) y en la interpretación de G1
antes del cierre editorial.

### Resolución y validación

Mantener la resolución por-run (cambiarla ahora invalidaría perfiles ya computados).

### Archivos

- `src/data/probes.py`
- `src/experiments/pilot.py`
- `docs/audits/AUDIT-2026-07-18-fa6231f.md`

## DEV-005 — Modo numérico de los perfiles P1 y dos hosts de entrenamiento

- **Fecha (UTC):** 2026-12-05
- **Fase / ticket:** P1 / T16–T17 (ESC-004 D9)
- **Clasificación:** reproducibilidad (metodológica menor)
- **Estado:** aceptada
- **Decisión relacionada:** ESC-004 D9; DEC-018

### Especificación

El plan exige capturar el entorno de cada ejecución y no fija los flags numéricos de inferencia.
ESC-004 D9 pide registrar el modo numérico exacto de los perfiles P1, calcular los perfiles
restantes de P1 en ese mismo modo, usar un modo estricto en baselines y registrar los flags en
cada evento de ledger nuevo.

### Ejecución observada

- Los perfiles canónicos de P1 se calcularon con los valores por defecto de PyTorch 2.8.0: TF32
  activo en convoluciones cuDNN, TF32 inactivo en matmul, `float32_matmul_precision="highest"`,
  sin `use_deterministic_algorithms`, `cudnn.deterministic=False` y `cudnn.benchmark=False`. Esos
  ledgers no registraban flags por evento, porque el requisito es posterior a ellos.
- Las 208 capturas de entrenamiento, reconstruidas desde la primera línea de cada `train.jsonl`
  (`environment/captures/`, índice `INDEX.json`), muestran el mismo software en todos los runs:
  Python 3.12.3, `torch 2.8.0+cu128` y el mismo grafo de paquetes. Hay dos hosts: 109 runs en una
  RTX 4090 de 48 GB (kernel 6.8.0-107) y 99 en una RTX 4090 de 24 GB (kernel 6.8.0-124).

### Impacto científico y de reproducibilidad

- TF32 en convoluciones redondea la mantisa a 10 bits. Puede afectar a ΔL de la SmallCNN en las σ
  más pequeñas (≤ 1e-3), donde ΔL es del orden del redondeo. Afecta igual a todos los perfiles
  canónicos, así que no introduce diferencias entre runs, pero los valores absolutos en esas σ no
  son reproducibles bit a bit con TF32 desactivado.
- Los dos hosts comparten arquitectura de GPU y software. Una diferencia sistemática por host no
  está medida.

### Resolución y validación

- `configure_inference_numerics("p1_legacy")` fija explícitamente el modo de los perfiles P1 en
  todo productor de perfiles de P1, incluidos los controles con etiquetas aleatorias, que entrenan
  en modo determinista y perfilan en el mismo proceso. Las baselines usan el modo `strict`, que
  falla si CUDA ya estaba inicializado.
- Cada evento nuevo registra los flags vivos, el modo, `device_name`, `driver`, `producer_sha` y
  la captura de entorno del proceso con su sha256.
- La comparación con TF32 desactivado (un re-perfil diagnóstico de un modelo CNN, ≈ 0,05 GPU-h) se
  hará antes de GNG-2 y se registrará aquí.

### Archivos

- `src/functional_metrics/fused_eval.py`
- `src/utils/environment.py`
- `environment/captures/`
- `tests/unit/test_numerics_environment.py`

## DEV-006 — G6 literal no evaluable en el piloto

- **Fecha (UTC):** 2026-12-05
- **Fase / ticket:** P1 / T17–T18 (ESC-004 D1)
- **Clasificación:** metodológica (gate)
- **Estado:** aceptada
- **Decisión relacionada:** ESC-004 D1; DEC-018

### Especificación

§12: G6 exige que el costo del perfil completo no supere el 30 % del costo de entrenamiento de
cada modelo.

### Ejecución observada

Sobre los 191 runs canónicos, la razón perfil A+B / entrenamiento por modelo tiene mediana 0,620,
p90 2,442 y máximo 3,077. Supera 0,30 en todos los runs con n_train = 5.000 y en el 47 % (CNN) y el
27 % (MLP) de los runs con n_train = 50.000. El perfil cuesta un tiempo casi fijo (máximo 163,9 s)
y un entrenamiento con n_train = 5.000 dura unos 30–40 s, así que la definición literal
falla por construcción en el piloto. ESC-004 H2 reportó 0,638 / 2,45 / 3,10 con su propia
extracción de tiempos. La definición literal ya no es un gate y B11 no le asigna tolerancia.

### Impacto científico y de reproducibilidad

Ninguno sobre estimandos u outcomes. Con la definición literal, GNG-1 solo podía devolver
HOLD-COST.

### Resolución y validación

ESC-004 D1 la sustituye por G6-piloto:

- costo absoluto A+B ≤ 180 s por modelo (máximo 163,9 s);
- agregado de la familia B ≤ 0,30 por estrato: 0,284 (CNN) y 0,205 (MLP), con los segundos de B
  aproximados como 512/1024 del tiempo A+B.

La definición literal se reporta íntegra en el informe GNG-1 y pasa a ser criterio de aceptación de
P2 en GNG-2. Valores recalculados en `artifacts/metrics/gng1_preflight.md`.

### Archivos

- `src/statistics/pilot_analysis.py`
- `artifacts/metrics/gng1_preflight.md`

## DEV-007 — SI idénticamente cero con las constantes provisionales

- **Fecha (UTC):** 2026-12-05
- **Fase / ticket:** P1 / T12, T18 (ESC-004 D3)
- **Clasificación:** metodológica (feature nombrada)
- **Estado:** aceptada
- **Decisión relacionada:** ESC-004 D3; DEC-018

### Especificación

FROZEN-06 define SI y PD con constantes provisionales (σ_mid = 0,03, ε_L = 0,1, τ_d = 0,01),
re-fijables con Fase 0 y DEV.

### Ejecución observada

Ninguna dirección de ningún run cumple ΔL > 0,1 y JSD ≤ 0,01: el mínimo de JSD entre direcciones
con ΔL > 0,1 es 0,0147. En σ = 0,03 el conjunto condicionante está vacío en 206 de 207 runs, y SI
se escribe como el centinela 0. SI es una columna constante (ESC-004 H1).

### Impacto científico y de reproducibilidad

Una de las dos features nombradas del endpoint P2 no tenía varianza. Cualquier correlación o
p-valor sobre ella habría sido un artefacto.

### Resolución y validación

- FEATURES_V1 v1.1.0 fija por regla las constantes de cada estrato: σ_mid 0,1 (CNN) y 0,5 (MLP),
  y τ_d como mediana agrupada de JSD en σ_mid. Las constantes viven en
  `configs/FEATURES_V1_strata.json`, generado por `scripts/fix_feature_constants.py`.
- SI y PD se calculan en forma cuantil por run.
- Recalculado: SI_Q tiene ICC 0,998 (CNN) y 0,991 (MLP) y no es degenerada.
- La forma original se reporta como sensibilidad, marcada como degenerada.
- `partial_corr` rechaza predictores constantes.

### Archivos

- `src/loss_profiles/features_v1.py`
- `configs/FEATURES_V1.yaml`
- `configs/FEATURES_V1_strata.json`
- `scripts/fix_feature_constants.py`

## DEV-008 — Celdas CDF conjuntas iguales a CDFs marginales

- **Fecha (UTC):** 2026-12-05
- **Fase / ticket:** P1 / T12, T18 (ESC-004 D5)
- **Clasificación:** metodológica (partición M/J)
- **Estado:** aceptada
- **Decisión relacionada:** ESC-004 D5; DEC-018

### Especificación

§3.2: el bloque marginal M contiene todos los resúmenes de las marginales, y el bloque conjunto J
añade la información conjunta.

### Ejecución observada

En la familia B con σ = 0,1, 13 de las 16 celdas no constantes J(ε, τ) = P[ΔL ≤ ε ∧ JSD ≤ τ] son
numéricamente iguales a P[ΔL ≤ ε] o a P[JSD ≤ τ] (R² > 0,999). Dentro de un run, ΔL y JSD son casi
comonótonos, así que J es el mínimo de las dos marginales. Las CDFs marginales umbral no estaban en
M (ESC-004 H4).

### Impacto científico y de reproducibilidad

El contraste M → J habría atribuido a la información conjunta lo que es información marginal.

### Resolución y validación

FEATURES_V1 v1.1.0 añade a M, por familia y σ, P[ΔL ≤ ε] y P[JSD ≤ τ] con los mismos cortes de la
rejilla CDF. M → J mide ahora solo el exceso conjunto. G2 se evalúa sobre el bloque conjunto no
degenerado (D2). Recalculado: CNN 18/21 y MLP 21/28 pares no redundantes; el bloque marginal da
0/28.

### Archivos

- `src/loss_profiles/features_v1.py`
- `configs/FEATURES_V1.yaml`
- `src/statistics/pilot_analysis.py`
