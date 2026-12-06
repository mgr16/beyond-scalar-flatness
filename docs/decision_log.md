# Decision log

> **Nota sobre los commits citados.** Los identificadores de commit de este documento (`7cb9205`,
> `fa6231f`, `0df91bf`, `6c8309d`, `c076b1a`, `d3099a7`, `8d66725`, `b8e3eaf`, `8e21ac2`, `3386b1c`,
> `f029425`, `9a0fd2f`, `e8cab57`, `7a74d54`, `817f571`, `8e6041f`, `eb8d5ec`, `7eae9f0`, `4725ed5`,
> `b33b941`, `c9fa45d`) se refieren al repositorio de desarrollo del proyecto, que no es público.
> Tienen un árbol de código idéntico al publicado: `b33b941` (huellas de git: `src`
> `bc3ac19318b717a2733f3084e6839b07bc5a4bad`, `scripts` `9eeca3db9f4dfb1e2b175c06d54ed89155d1c6b3`,
> `configs` `84559421cdbfc09e71a1b8eb3f7b9844373f2e6c`, `experiments`
> `1e7881e3e226aefeac0cc8d9507ba893e971a434`, `pyproject.toml`
> `fbf1d28fd652dbf461df15c8b89bef93fb24c785`, `uv.lock` `bf3b42574df8d3b28b40bca6c08f2fce3c061be1`,
> `Makefile` `44d80b635e0dfb300590f553e6b20c5f79fb5a3a`). La procedencia del código publicado se
> verifica por huella de git (tree hash) de las rutas ejecutables; ver
> `artifacts/registry/approved_code_trees.json`.

Registro append-only de decisiones operativas y metodológicas menores. Las decisiones críticas
se documentan además como `docs/escalations/ESC-XXX.md`.

## DEC-001 — Metadatos y lock de uv en la raíz del repositorio

- **Fecha (UTC):** 2026-07-17
- **Fase / ticket:** P0 / T00
- **Nivel:** 1 operativa
- **Responsable:** ejecución delegada
- **Escalamiento requerido:** no

### Contexto

La figura de §7.2 comenta `pyproject.toml` y `uv.lock` bajo `environment/`, mientras T00 los
enumera como artefactos del proyecto y el manifiesto fija `repo_root: "."`. `uv`, los build
backends y las herramientas de editor descubren ambos archivos desde la raíz del proyecto.

### Alternativas consideradas

1. Guardarlos en `environment/` y exigir `--project environment` en cada comando.
2. Guardarlos en la raíz y reservar `environment/` para capturas por ejecución.

### Decisión

Se adopta la alternativa 2. `pyproject.toml` y `uv.lock` quedan en la raíz; `environment/`
contiene únicamente capturas de plataforma y dependencias vinculadas desde el registry.

### Justificación

La raíz coincide con `repo_root`, permite que `uv sync`, pytest, ruff, mypy, pre-commit y el
backend de build compartan una única frontera de proyecto y evita flags divergentes.

### Validación

Se valida sintaxis TOML con `tomllib`, descubrimiento de pytest desde la raíz, consistencia de
los comandos del `Makefile` y resolución completa del grafo en el `uv.lock` de raíz.

### Impactos y reversibilidad

- **Impacto científico:** ninguno.
- **Impacto de cómputo:** ninguno.
- **Tickets afectados:** infraestructura de todos los tickets.
- **Reversibilidad:** alta; mover los archivos requeriría actualizar comandos y CI.

### Archivos

- `pyproject.toml`
- `uv.lock`
- `environment/README.md`

## DEC-010 — Inferencia cluster-robust coherente para el modelo gaussiano

- **Fecha (UTC):** 2026-07-17
- **Fase / ticket:** P1 / T14, T18
- **Nivel:** 2 metodológica menor
- **Responsable:** ejecución delegada
- **Escalamiento requerido:** no

### Contexto

La primera implementación combinaba coeficientes condicionales de `MixedLM` con errores estándar
de un GEE marginal. Aunque ambos modelos usaban la misma fórmula, esos parámetros y esa matriz de
covarianza no pertenecen al mismo estimador y no constituyen inferencia válida.

### Alternativas consideradas

1. Conservar betas de `MixedLM` y sus errores estándar de Hessiano, renunciando a robustez por
   clúster.
2. Reajustar `MixedLM` en un bootstrap de 2.000 celdas, con alto costo y problemas de convergencia
   en remuestras pequeñas.
3. Usar GEE gaussiano con link identidad, correlación exchangeable por celda y sandwich robusto
   tanto para los coeficientes como para su incertidumbre.

### Decisión

Se adopta la alternativa 3. La estructura exchangeable es la covarianza marginal inducida por un
intercepto aleatorio gaussiano, conserva la especificación de media y el agrupamiento por celda,
y produce betas, errores, p-values e intervalos desde una única ecuación de estimación coherente.
El nombre público histórico `fit_mixedlm` se conserva por compatibilidad, pero cada resultado
declara `estimator=gaussian_exchangeable_gee`.

### Validación

Tests sintéticos recuperan efectos principales e interacciones y comprueban igualdad exacta entre
las betas/SE publicadas y las del único resultado GEE. Ruff y mypy están limpios en el módulo de
estadística.

### Impactos y reversibilidad

- **Impacto científico:** corrige inferencia inválida; la interpretación es poblacional/marginal,
  explícitamente documentada.
- **Impacto de cómputo:** menor que un bootstrap repetido de `MixedLM`.
- **Tickets afectados:** T14, T18, T23.
- **Reversibilidad:** alta; un bootstrap cluster-aware de `MixedLM` podría añadirse como
  sensibilidad sin cambiar datos ni endpoints.

### Archivos

- `src/statistics/mixed_models.py`
- `tests/unit/test_statistics.py`
- `docs/statistical_inference.md`
- `Makefile`

## DEC-002 — Acotar NumPy por compatibilidad con Python 3.11 y mypy

- **Fecha (UTC):** 2026-07-17
- **Fase / ticket:** P0 / T00
- **Nivel:** 1 operativa
- **Responsable:** ejecución delegada
- **Escalamiento requerido:** no

### Contexto

El proyecto soporta Python ≥3.11 y ejecuta mypy con `python_version = "3.11"`. La resolución sin
cota superior admitía NumPy 2.5.1, cuyos stubs publicados emplean sintaxis que mypy interpreta
solo para Python 3.12, haciendo fallar el lint aun cuando el código BSF era válido.

### Alternativas consideradas

1. Mantener NumPy sin cota y excluir sus stubs del análisis estático.
2. Acotar NumPy a la última serie compatible con el mínimo de Python declarado.

### Decisión

Se adopta la alternativa 2: `numpy>=2.0,<2.5`. El lock resuelve NumPy 2.4.6.

### Justificación

Conserva el contrato Python 3.11, mantiene una versión moderna de NumPy y evita debilitar mypy
con exclusiones globales de dependencias.

### Validación

Se regeneró `uv.lock`; la resolución selecciona NumPy 2.4.6 y mypy puede analizar el proyecto
con el target mínimo declarado.

### Impactos y reversibilidad

- **Impacto científico:** ninguno; no cambia algoritmos ni precisión numérica congelada.
- **Impacto de cómputo:** ninguno.
- **Tickets afectados:** tooling transversal.
- **Reversibilidad:** alta tras verificar que una serie posterior restaura soporte de stubs para
  Python 3.11 o elevar formalmente el mínimo de Python.

### Archivos

- `pyproject.toml`
- `uv.lock`

## DEC-003 — Holdout estratificado 80/20 para Covertype

- **Fecha (UTC):** 2026-07-17
- **Fase / ticket:** P0 / T02
- **Nivel:** 2 metodológica menor
- **Responsable:** ejecución delegada
- **Escalamiento requerido:** no

### Contexto

FROZEN-09 exige separar `train_pool` del test antes de construir `train_fit`, `probe_pool` y
`val_sanity`, pero Covertype no publica una partición oficial train/test. Era necesario definir
el holdout sin consultar outcomes ni introducir selección posterior.

### Alternativas consideradas

1. Usar toda la población como training pool y obtener el test desde ella más adelante.
2. Reservar de antemano un 20 % aleatorio sin estratificar.
3. Reservar de antemano un 20 % estratificado por clase, seeded con la semilla maestra.

### Decisión

Se adopta la alternativa 3: una partición poblacional determinista 80/20, estratificada por las
siete clases con seed 20260716. Los índices se ordenan tras el muestreo; el 80 % restante
(464 809 observaciones) es el único input de la partición training-side canónica.

### Justificación

Preserva un test sellado antes de cualquier entrenamiento, mantiene las proporciones de clase en
un dataset desbalanceado y aplica la misma semilla maestra del proyecto. No usa outcomes ni el
contenido del futuro lockbox para decidir la separación.

### Validación

La función `covertype_population_indices` usa `train_test_split(..., stratify=y,
random_state=20260716)`. La training population resultante tiene 464 809 filas y su partición
training-side produce el SHA-256 documentado en `docs/split_hashes.md`.

### Impactos y reversibilidad

- **Impacto científico:** fija la población de inferencia tabular y evita leakage de test.
- **Impacto de cómputo:** despreciable.
- **Tickets afectados:** T02, T05, T19–T23 para Covertype.
- **Reversibilidad:** baja después de iniciar runs; por eso queda congelada antes del cómputo.

### Archivos

- `src/data/covertype.py`
- `src/evaluation/outcomes.py`
- `docs/split_hashes.md`

## DEC-004 — Transferencia MPS→CPU antes de toda acumulación fp64

- **Fecha (UTC):** 2026-07-17
- **Fase / ticket:** P0 / T06–T10
- **Nivel:** 1 operativa
- **Responsable:** ejecución delegada
- **Escalamiento requerido:** no

### Contexto

El primer intento del smoke M0 completó el entrenamiento inicial pero falló antes de producir
filas de perfil. En MPS, `tensor.to(device="cpu", dtype=torch.float64)` intenta aplicar el dtype
no soportado antes de materializar la transferencia y produce `TypeError`. FROZEN-01 exige
acumulación fp64, no que ésta ocurra en el acelerador.

### Alternativas consideradas

1. Ejecutar todos los perfiles en CPU y conservar el cast combinado.
2. Transferir explícitamente a CPU y, en una segunda operación, convertir a fp64.
3. Acumular en fp32 en MPS.

### Decisión

Se adopta la alternativa 2 para pérdidas, normas de perturbación, Fisher y transformaciones BN.
El registro del intento fallido se conserva; el smoke se reinicia bajo un `code_sha` nuevo para
impedir que artefactos producidos con código distinto compartan `run_id`.

### Justificación

Mantiene literalmente la precisión fp64 congelada, funciona en CPU/CUDA/MPS y preserva el
linaje del intento fallido sin reutilización silenciosa.

### Validación

Una prueba de integración ejecutada fuera del sandbox en el Apple M2 cubre suma fp64, norma,
familias A/B y una fila fused completa: `1 passed`. La suite portable queda en 64 tests verdes
y una prueba MPS condicional.

### Impactos y reversibilidad

- **Impacto científico:** ninguno; la definición numérica no cambia.
- **Impacto de cómputo:** una transferencia pequeña por evaluación y reinicio de un único run.
- **Tickets afectados:** T06, T07, T08 y M0.
- **Reversibilidad:** alta, aunque volver al cast combinado rompería MPS.

### Archivos

- `src/perturbations/direction_bank.py`
- `src/perturbations/families.py`
- `src/perturbations/symmetry.py`
- `src/functional_metrics/fused_eval.py`
- `tests/integration/test_mps_smoke.py`

## DEC-005 — Exclusión mutua y requeue explícito para grids

- **Fecha (UTC):** 2026-07-17
- **Fase / ticket:** P0 / T08–T10
- **Nivel:** 1 operativa
- **Responsable:** ejecución delegada
- **Escalamiento requerido:** no

### Contexto

Un comando de terminal devolvió el control sin exponer su PID mientras `make m0` seguía activo.
Un segundo smoke sobre el mismo worktree dirty reencoló una fila `running`, lo que permitía dos
procesos sobre el mismo run. Los cuatro runs canónicos del commit `7cb9205` ya estaban completos
y no fueron modificados.

### Alternativas consideradas

1. Borrar los intentos no canónicos y continuar sin protección adicional.
2. Conservarlos, añadir un lock exclusivo de grid y exigir una bandera explícita para reencolar
   filas `running` después de auditar que el proceso es stale.

### Decisión

Se adopta la alternativa 2. `train_grid.py` mantiene un `flock` no bloqueante durante toda la
ejecución, `--resume` ya no reencola automáticamente estados `running`, y cualquier
`BaseException` marca el run fallido antes de propagarse. Los intentos dirty se conservan fuera
del conjunto canónico; `validate_m0.py` selecciona el único `code_sha` del Parquet combinado.

### Justificación

Evita corrupción por escritores concurrentes, hace explícita la recuperación de procesos stale
y conserva un rastro completo sin mezclarlo con los artefactos científicos aceptados.

### Validación

Se confirmó que no quedaron procesos `train_grid` activos; la fila interrumpida quedó `failed`.
El validador M0 encuentra cuatro runs canónicos, 4096 claves únicas y tres intentos no canónicos
retenidos, y emite `M0 / GNG-0: PASS`.

### Impactos y reversibilidad

- **Impacto científico:** ninguno; `raw_smoke.parquet` y sus cuatro runs no cambiaron.
- **Impacto de cómputo:** un run duplicado completo y otro interrumpido, fuera del presupuesto
  científico canónico.
- **Tickets afectados:** T08, T10 y todos los grid runners futuros.
- **Reversibilidad:** alta, aunque retirar el lock reduciría la seguridad de resume.

### Archivos

- `scripts/train_grid.py`
- `scripts/validate_m0.py`
- `docs/decision_log.md`

## DEC-006 — Selección reproducible de la subpoblación matched-loss

- **Fecha (UTC):** 2026-07-17
- **Fase / ticket:** P1 / T16
- **Nivel:** 2 metodológica menor
- **Responsable:** ejecución delegada
- **Escalamiento requerido:** no

### Contexto

El plan congela 16 runs matched-loss y exige pares a igual train CE, pero no enumera qué celdas
del LHS deben recibir el cuarto run ni cómo formar los ocho pares antes de observar outcomes.

### Alternativas consideradas

1. Elegir las primeras 16 celdas según su identificador.
2. Elegir celdas después del entrenamiento para aproximar gaps observados.
3. Formar pares limpio/ruidoso dentro de arquitectura × `n_train`, minimizando la distancia de
   Hamming en los otros cinco factores, antes de entrenar.

### Decisión

Se adopta la alternativa 3. En cada uno de los cuatro estratos arquitectura × `n_train` se
seleccionan dos asignaciones limpio/ruidoso de costo mínimo, con desempate lexicográfico estable.
Cada celda seleccionada recibe `seed_index=3`, target CE 0.05 y cap de 120 épocas. El algoritmo
queda congelado por código y test antes de producir outcomes.

### Justificación

Mantiene balance de arquitectura, tamaño muestral y ruido; aproxima pares que difieren en un
factor científicamente relevante sin usar resultados posteriores y conserva el clúster de la
celda original.

### Validación

El LHS efectivo usa el intento 282, contiene 64 combinaciones binarias únicas con marginales
32/32, y el plan resultante contiene 192 runs canónicos más 16 matched en ocho pares, cada uno
con niveles de ruido `{0.0, 0.2}`.

### Impactos y reversibilidad

- **Impacto científico:** fija una ambigüedad de selección sin consultar outcomes.
- **Impacto de cómputo:** exactamente los 16 runs ya presupuestados.
- **Tickets afectados:** T16–T18.
- **Reversibilidad:** baja una vez iniciado el piloto; por eso se fija antes del cómputo.

### Archivos

- `src/experiments/pilot.py`
- `src/experiments/pilot_runner.py`
- `experiments/pilot.yaml`
- `tests/unit/test_pilot.py`

## DEC-007 — smECE escalable en poblaciones completas

- **Fecha (UTC):** 2026-07-17
- **Fase / ticket:** P1 / T16
- **Nivel:** 2 metodológica menor
- **Responsable:** ejecución delegada
- **Escalamiento requerido:** no

### Contexto

La implementación exacta del smECE secundario evalúa una matriz kernel `n × n`. Para un train
propio de 50.000 ejemplos requeriría 2.500 millones de pesos por run, aunque ECE-15 —el outcome
primario congelado— es lineal.

### Alternativas consideradas

1. Omitir smECE en runs grandes.
2. Submuestrear ejemplos con una nueva semilla.
3. Mantener el estimador exacto hasta 4.096 ejemplos y usar, por encima de ese umbral, la misma
   gaussiana sobre una rejilla determinista de 512 bins, ponderada por todos los ejemplos.

### Decisión

Se adopta la alternativa 3. El bandwidth y la definición de error medio sobre confidencias
observadas no cambian; solo se aproximan las sumas kernel por una rejilla fina. ECE-15, accuracy,
NLL y Brier permanecen exactos.

### Justificación

Usa todos los ejemplos, no añade aleatoriedad y reduce memoria/tiempo de cuadráticos a acotados.
smECE es un endpoint secundario y su algoritmo numérico no figura entre las decisiones FROZEN.

### Validación

En una muestra sintética de 1.000 observaciones, con bandwidth 0.05, el error absoluto contra el
estimador exacto es menor que 0.002. Una prueba con 4.097 observaciones recorre la ruta acotada y
verifica finitud y rango `[0,1]`.

### Impactos y reversibilidad

- **Impacto científico:** solo aproximación numérica documentada de un outcome secundario.
- **Impacto de cómputo:** evita materializar matrices de decenas de GB por run.
- **Tickets afectados:** T16, T20, T23–T27.
- **Reversibilidad:** alta; se puede aumentar la rejilla y comparar sin cambiar datos/modelos.

### Archivos

- `src/evaluation/outcomes.py`
- `tests/unit/test_pilot.py`

## DEC-008 — Forward lógico de perfiles con activaciones acotadas

- **Fecha (UTC):** 2026-07-17
- **Fase / ticket:** P1 / T16
- **Nivel:** 1 operativa
- **Responsable:** ejecución delegada
- **Escalamiento requerido:** no

### Contexto

FROZEN-01/03 requieren evaluar 4.096 inputs de train y 1.024 de probe por perturbación. Un único
batch físico de 5.120 imágenes conserva la aritmética pero presiona varios GB de activaciones en
SmallCNN y fue más lento en el Apple M2 de ejecución.

### Alternativas consideradas

1. Mantener un único batch físico de 5.120.
2. Reducir `train_eval` o probe.
3. Mantener el pase lógico fusionado y dividir exclusivamente el forward en bloques físicos de
   hasta 1.024, concatenando logits antes de calcular pérdidas y distancias.

### Decisión

Se adopta la alternativa 3. No cambia ninguna observación, dirección, métrica, suma fp64 ni clave
de perfil; solo limita memoria de activaciones.

### Justificación

La división por batches es una optimización operativa estándar y deja intacto el estimando. La
alternativa 2 violaría decisiones congeladas.

### Validación

Las pruebas de métricas/perfiles siguen reproduciendo filas exactas, CDFs y resume. Una prueba
MPS real de SmallCNN con los 5.120 inputs completó sin OOM; el batch completo también se midió y
resultó más lento, por lo que 1.024 queda como valor portable.

### Impactos y reversibilidad

- **Impacto científico:** ninguno.
- **Impacto de cómputo:** memoria acotada; más llamadas forward por perturbación.
- **Tickets afectados:** T08, T16, T20.
- **Reversibilidad:** alta mediante `model.profile_batch_size`.

### Archivos

- `src/functional_metrics/fused_eval.py`
- `tests/unit/test_functional_metrics.py`
- `tests/unit/test_profile_builder.py`

## DEC-009 — Precisión Monte Carlo de la simulación T15

- **Fecha (UTC):** 2026-07-17
- **Fase / ticket:** P1 / T15
- **Nivel:** 1 operativa
- **Responsable:** ejecución delegada
- **Escalamiento requerido:** no

### Contexto

T15 congela efectos, estructura de clúster, estimador y orden previo a T18, pero no fija el número
de meta-datasets sintéticos. La implementación permite 200 por punto; la matriz completa tiene 24
puntos y cada uno usa nested group-CV más B=2.000 bootstraps.

### Alternativas consideradas

1. Ejecutar 200 meta-datasets por punto antes de continuar.
2. Ejecutar 50 por punto, conservar B=2.000 y declarar explícitamente el error Monte Carlo.

### Decisión

Se adopta la alternativa 2 para el primer reporte preregistrado: 50 meta-datasets por cada uno de
los 24 puntos, seed 20260717 y B=2.000. El informe muestra detecciones, MC SE, media/SD del
estimador y ancho medio de IC; la MC SE binomial máxima es 0,071.

### Justificación

La curva es suficientemente precisa para mostrar que el efecto 0,05 no alcanza 80 % en N=192/216
y que el N principal fijado no debe reducirse. El N=432 permanece congelado por el plan, no se
elige de la curva. Aumentar réplicas es una mejora de precisión permitida, nunca una vía para
cambiar endpoints después de outcomes.

### Validación

La calibración de señal usa solo sintéticos; el nulo obtuvo 0/50 rechazos en los seis tamaños y el
reporte contiene todos los efectos `{0, 0.02, 0.05, 0.10}` y tamaños preregistrados. Tests comparan
el bootstrap vectorizado con el estimador de referencia.

### Impactos y reversibilidad

- **Impacto científico:** incertidumbre Monte Carlo visible; ningún dato empírico fue leído.
- **Impacto de cómputo:** reduce en 75 % la primera corrida T15.
- **Tickets afectados:** T15 y la interpretación de potencia en T18.
- **Reversibilidad:** alta; puede añadirse una corrida de mayor precisión antes de T18 como
  enmienda versionada, manteniendo semilla/pipeline y sin mirar outcomes.

### Archivos

- `src/statistics/power_sim.py`
- `scripts/power_sim.py`
- `artifacts/metrics/power_report.md`
- `tests/unit/test_power_sim.py`

## DEC-012 — Evidencia T15 en dos estados y guard de ICC medido

> Nota de auditoría (2026-07-18): esta entrada se registró originalmente con el
> identificador DEC-010, que ya pertenecía a la decisión de inferencia GEE. Se renumera a
> DEC-012 para restaurar la unicidad de identificadores; el contenido no cambia.

- **Fecha (UTC):** 2026-07-18
- **Fase / ticket:** P1 / T15–T18
- **Nivel:** 2 metodológica menor
- **Responsable:** ejecución delegada
- **Escalamiento requerido:** no

### Contexto

La primera corrida sintética T15 usó fiabilidad 0,90 como supuesto outcome-blind y produjo un
informe no versionado que se describía como completo. El plan, sin embargo, pide una fiabilidad
plug-in del piloto. El ICC puede materializarse desde bancos de perturbación sin leer outcomes,
por lo que no existe conflicto entre medirlo después de los perfiles y ejecutar T15 antes del
primer análisis T18.

### Alternativas consideradas

1. Aceptar el supuesto 0,90 como evidencia T15 definitiva.
2. Prohibir cualquier simulación hasta completar todos los controles y outcomes.
3. Separar informes de diseño `PROVISIONAL` de evidencia `FINAL`, permitiendo que solo el segundo,
   ligado por SHA256 al ICC medido y outcome-blind, desbloquee T18.

### Decisión

Se adopta la alternativa 3. Un valor explícito de fiabilidad genera únicamente un informe
`PROVISIONAL`; el CLI requiere `--reliability-artifact` para generar `FINAL`. El artefacto medido
debe cubrir ambos estratos, 30 modelos por estrato, tres bancos y n_delta 64 o 128. El informe
embebe hashes de configuración, lineage, registro de semillas y artefacto ICC.

Antes de abrir `meta.parquet`, T18 exige simultáneamente estado `FINAL`, coincidencia del hash ICC,
ruta canónica, presencia del informe en un commit ancestro y ausencia de cambios posteriores. La
semilla maestra vuelve al contrato global 20260716 y toda aleatoriedad T15 se deriva por namespace
y propósito; la corrida V1 con seed 20260717 queda supersedida y no puede desbloquear análisis.

### Justificación

Hace ejecutable la frase "fiabilidad plug-in del piloto" sin contaminarla con outcomes, evita que
un default configurable se convierta accidentalmente en evidencia y fortalece el orden T15→T18.
La separación no cambia efectos, estimador, tamaños, B=2.000 ni las 50 réplicas de DEC-009.

### Validación

Tests prueban que un informe `PROVISIONAL` no satisface el guard, que el marcador `FINAL` conserva
hashes y seeds, que un ICC ausente/modificado bloquea T18 y que el meta-dataset no se abre antes de
superar la comprobación Git+lineage.

### Impactos y reversibilidad

- **Impacto científico:** mayor fidelidad al plan; ningún outcome fue leído.
- **Impacto de cómputo:** T15 final se ejecuta después de producir ICC y antes de T18.
- **Tickets afectados:** T15, T17 (modo reliability-only) y T18.
- **Reversibilidad:** el informe provisional puede regenerarse libremente; relajar el guard final
  requeriría una nueva decisión metodológica previa a outcomes.

### Archivos

- `src/statistics/power_sim.py`
- `src/statistics/pilot_analysis.py`
- `scripts/power_sim.py`
- `scripts/run_controls.py`
- `docs/gng1_input_schema.md`
- `tests/unit/test_power_sim.py`
- `tests/unit/test_pilot_analysis.py`

## DEC-011 — PyTorch 2.8 y CUDA 12.8 como runtime canónico del piloto

- **Fecha (UTC):** 2026-07-18
- **Fase / ticket:** P1 / preflight T15–T16
- **Nivel:** 1 operativa
- **Responsable:** ejecución delegada
- **Escalamiento requerido:** no

### Contexto

El plan exige Python y PyTorch pinneados y la variante CUDA documentada, pero el proyecto solo
declaraba `torch>=2.4,<3`. La resolución del 18 de julio seleccionó PyTorch 2.13.0 con CUDA 13.0.
El preflight previo a outcomes sobre la RTX 4090 alquilada verificó un driver 570.211.01,
compatible con CUDA 12.8, y la primera asignación desde el entorno congelado falló antes de
entrenar porque CUDA 13 requiere un driver posterior. La plantilla oficial ya había validado en
el mismo host PyTorch 2.8.0 con CUDA 12.8.

### Alternativas consideradas

1. Terminar el Pod y buscar otro host Community con driver para CUDA 13.
2. Sobrescribir PyTorch manualmente después de cada `uv sync`, dejando el lock y el runtime en
   desacuerdo.
3. Pinnear una pareja oficial compatible y registrar el índice CUDA por plataforma.

### Decisión

Se adopta la alternativa 3. El proyecto fija `torch==2.8.0` y `torchvision==0.23.0`. Linux y
Windows resuelven ambos paquetes exclusivamente desde el índice oficial `pytorch-cu128`; macOS
cae a PyPI para las mismas versiones. El runbook exige un host compatible con CUDA 12.8 o
posterior y comprueba versión, runtime y disponibilidad antes de tests y perfiles.

### Justificación

PyTorch publica oficialmente esa pareja para CUDA 12.8. La decisión satisface el mínimo
congelado PyTorch ≥2.4, coincide con la capacidad del host ya validado y convierte en explícito el
pin que el plan de reproducibilidad exigía. Evita tanto depender de disponibilidad incierta de
hosts CUDA 13 como mantener una mutación post-lock imposible de auditar.

### Validación

Regenerar `uv.lock`; sincronizar desde cero en macOS y Linux; ejecutar la suite completa en ambos;
verificar en Linux `2.8.0+cu128`, runtime `12.8`, `torch.cuda.is_available() == True`; ejecutar el
preflight SmallCNN de ocho direcciones y capturar tiempo, VRAM, driver y GPU.

### Impactos y reversibilidad

- **Impacto científico:** ninguno sobre el diseño; se congela el runtime antes de outcomes.
- **Impacto de cómputo:** evita un Pod nuevo y hace ejecutable el piloto en drivers CUDA 12.8.
- **Tickets afectados:** tooling transversal, T15–T18 y T28.
- **Reversibilidad:** una actualización futura requiere otra decisión, nuevo lock y auditoría de
  tolerancias antes de observar outcomes.

### Archivos

- `pyproject.toml`
- `uv.lock`
- `README.md`
- `docs/REPRODUCING.md`
- runbook operativo del pod (documento interno)

## DEC-013 — Baselines aceptan perfiles ICC y seleccionan la réplica canónica

- **Fecha (UTC):** 2026-07-21
- **Fase / ticket:** P1 / T11
- **Nivel:** 1 operativa
- **Responsable:** ejecución delegada
- **Escalamiento requerido:** no

### Contexto

La Fase 1 escribe las réplicas ICC 1 y 2 en el mismo Parquet que la réplica canónica 0 para los
60 runs congelados de fiabilidad. `compute_baselines.py` ya fija `replicate_id=0` al calcular los
baselines derivados del perfil, pero su validación de entrada exigía por error que el conjunto
completo de IDs fuese exactamente `{0}`. Por ello habría rechazado los perfiles ICC válidos antes
de aplicar la selección canónica.

### Alternativas consideradas

1. Eliminar o copiar fuera de banda las filas ICC antes de ejecutar baselines.
2. Mantener un segundo artefacto de perfil exclusivamente canónico.
3. Validar que la réplica 0 esté presente y conservar las réplicas adicionales en el artefacto.

### Decisión

Se adopta la alternativa 3. La lectura de perfiles exige al menos una fila con
`replicate_id == 0`; `validate_feature_profile` conserva el gate exacto de las 1.024 filas A/B
canónicas, y la batería de baselines continúa recibiendo explícitamente `replicate_id=0`.

### Justificación

La corrección hace ejecutable el diseño congelado 3×30 sin mutar artefactos ni cambiar qué banco
alimenta los baselines. Las réplicas 1 y 2 siguen reservadas para la estimación de fiabilidad.

### Validación

Un test de regresión construye un perfil con IDs `{0, 1, 2}`, verifica que se acepta y comprueba
que `{1, 2}` falla por ausencia de la canónica. Los tests unitarios del script y Ruff pasan.

### Impactos y reversibilidad

- **Impacto científico:** ninguno; la réplica canónica 0 permanece congelada como entrada.
- **Impacto de cómputo:** evita que Fase 2 falle antes del primer run ICC.
- **Tickets afectados:** T11, T16 y el gate previo a T18.
- **Reversibilidad:** alta; revertir restaura el fallo operativo, no un método alternativo.

### Archivos

- `scripts/compute_baselines.py`
- `tests/unit/test_compute_baselines_script.py`

## DEC-014 — La muestra de simetrías se interpreta por estrato

- **Fecha (UTC):** 2026-07-21
- **Fase / ticket:** P1 / T17
- **Nivel:** 1 operativa
- **Responsable:** ejecución delegada
- **Escalamiento requerido:** no

### Contexto

El plan congelado y `experiments/controls.yaml` especifican 24 modelos de simetría **por
estrato**. `_symmetry_rows` pasaba ese valor al selector cuyo argumento significa conteo total;
con dos estratos habría elegido 12+12, aunque el reporte declararía 24 por estrato.

### Alternativas consideradas

1. Mantener 24 modelos totales y corregir solamente el texto del reporte.
2. Duplicar el valor configurado en YAML para compensar la semántica del selector total.
3. Usar el selector existente cuyo contrato es explícitamente `count_per_stratum`.

### Decisión

Se adopta la alternativa 3. T17 selecciona determinísticamente 24 modelos de cada estrato antes de
aplicar una permutación y los tres reescalados ReLU congelados.

### Justificación

La corrección restaura literalmente §4.6 y evita que un reporte con cobertura falsa pase el gate.
No cambia modelos, ataques, alphas, features ni umbrales.

### Validación

Un test de regresión intercepta la selección usada por `_symmetry_rows` y exige que el valor
configurado llegue como conteo por estrato. Los 11 tests unitarios de controles pasan y Ruff queda
verde.

### Impactos y reversibilidad

- **Impacto científico:** restaura la cobertura preregistrada de 24 modelos por estrato.
- **Impacto de cómputo:** añade 24 fuentes × 4 ataques = 96 perfiles frente al bug; el guard de
  presupuesto continúa siendo obligatorio antes de cada trabajo.
- **Tickets afectados:** T17 y G5.
- **Reversibilidad:** alta a nivel de código; reducir la muestra requeriría una decisión
  metodológica previa a resultados.

### Archivos

- `src/experiments/controls.py`
- `tests/unit/test_controls.py`

## DEC-015 — Contabilidad ledger-first y reanudación transaccional de baselines

- **Fecha (UTC):** 2026-07-21
- **Fase / ticket:** P1 / T11
- **Nivel:** 1 operativa
- **Responsable:** ejecución delegada
- **Escalamiento requerido:** no

### Contexto

El runner de baselines comprobaba el cap solamente después de calcular y publicar cada fila. Un
corte entre el cómputo, la actualización del registry y el JSONL podía perder o duplicar la carga;
además, `NaN` en horas hacía fallar abierto el comparador y un `replicate_id` fraccionario podía
superar la coerción entera del gate de lineage.

### Alternativas consideradas

1. Conservar el orden existente y reconciliar manualmente cada interrupción.
2. Actualizar primero el registry, sin evidencia durable que permita distinguir un retry.
3. Registrar cada intento con eventos durables `started`, `finished` y `committed`, y publicar la
   fila validada solamente después de confirmar su cargo.

### Decisión

Se adopta la alternativa 3. Antes de usar GPU se valida un snapshot inmutable de población y
lineage, horas finitas y una reserva positiva conservadora bajo el cap. Un lock global derivado del
registry serializa prechecks e intentos aunque se usen outputs distintos. Cada intento congela las
horas previas; su terminal registra tiempo, estado y target; la confirmación se escribe después de
sumar el cargo atómicamente al registry. Un terminal sin confirmar se reconcilia de forma
idempotente, mientras que una diferencia ambigua detiene el resume sin sobrescribir cargos
concurrentes o posteriores. Un intento abierto exige horas auditadas explícitas. El terminal
`done` contiene además la fila canónica validada y su SHA-256: si ocurre un corte antes del Parquet,
el resume la reconstruye sin GPU y antes de comprobar de nuevo el cap. Un binding persistente
impide cambiar output, ledger o snapshot para ocultar un intento abierto; la reserva mínima de
1 GPU-h no se puede reducir y todo overrun histórico detiene el siguiente claim.

### Justificación

El JSONL queda como evidencia durable de intención y confirmación, y el registry conserva la suma
canónica usada por el guard de 36 h. Los cargos legítimos de fases posteriores pueden superar el
target confirmado sin que una auditoría de baselines los reduzca. Las horas no finitas, targets
imposibles, intentos solapados, outputs sin un éxito confirmado o con hash distinto y réplicas
distintas de cero fallan cerrado.

### Validación

Los tests focales cubren idempotencia, resume por run, reserva previa al cap, publicación de la
fila que cruza el cap, recuperación commit→output sin GPU, rechazo de horas/configuración
inválidas, snapshot inmutable, reconciliación de un corte auditado, cargos posteriores no
destructivos, intentos solapados, filas computadas inválidas y hashes de output alterados.
Resultado: 25 tests focales y la suite completa (228 passed, 1 skipped) quedan verdes; Ruff, mypy
del script y el lint integral también pasan antes de transportar este cambio al pod.

### Impactos y reversibilidad

- **Impacto científico:** ninguno; no cambia modelos, muestras, métricas ni selección canónica.
- **Impacto de cómputo:** evita recomputación no contabilizada y bloquea nuevos intentos sin
  headroom; el tiempo de ledger/publicación se contrasta además con Billing Explorer.
- **Condición operativa:** las fases se ejecutan secuencialmente; el smoke debe confirmar que
  1 GPU-h es un upper bound holgado. Un overrun se detecta y detiene después del intento.
- **Tickets afectados:** T11, gate de presupuesto de P1 y recuperación operativa de Fase 2.
- **Reversibilidad:** el protocolo puede revertirse antes del primer baseline; una vez creado su
  ledger v2 debe conservarse o migrarse explícitamente.

### Archivos

- `scripts/compute_baselines.py`
- `tests/unit/test_compute_baselines_script.py`

## DEC-016 — Asignación del rol de ejecución (reservada por ESC-004; pendiente de ratificación)

- **Fecha (UTC):** 2026-12-05
- **Fase / ticket:** P1 / ESC-004 (Registro)
- **Nivel:** 3 (autorización de gasto)
- **Responsable:** Marco García (ratificación pendiente)
- **Escalamiento requerido:** no
- **Estado:** reservada; sin decisión registrada

### Contexto

ESC-004 reserva este número para que el autor ratifique en una línea la asignación del rol de
ejecución desde el 2026-09-01 y la herencia de la autorización permanente de gasto del 2026-07-18
(plan de reanudación de P1, §7). ESC-004 fija también DEC-017 y DEC-018, así que DEC-016 no puede
reutilizarse para otra decisión sin romper esas referencias.

### Decisión

Ninguna todavía. La entrada existe para que el registro no tenga huecos. Hasta la ratificación no
se gasta GPU (plan de reanudación de P1, cabecera); el trabajo CPU de AMD-003 no la requiere. La
ratificación se añadirá al final de esta entrada, con su fecha, sin modificar lo anterior.

### Ratificación (2026-12-06)

Ratificado por Marco García (2026-12-06): desde el 2026-09-01 el rol de ejecución puede
desempeñarse mediante ejecución delegada, con la autorización permanente
del 2026-07-18 (gasto dentro del cap de 36 GPU-h y del saldo existente; fuera de ella: Terminate sin
backup verificado, recargas de saldo y puntos ESPERAR). Mientras rija la pausa de DEC-019 no se
gasta GPU; reanudar P1 requiere una decisión nueva del autor.

## DEC-017 — AMD-002 ratificada y procedencia por huella de árbol; AMD-003 abierta (lote 1)

- **Fecha (UTC):** 2026-12-05
- **Fase / ticket:** P1 / ESC-004 (D8); AMD-003, lote 1
- **Nivel:** 3 (contrato de procedencia)
- **Responsable:** Marco García (decisión); ejecución delegada (implementación)
- **Escalamiento requerido:** no; decisión del autor que sustituye el mecanismo de ESC-004 D8.2

### Contexto

ESC-004 (D8) ratificó DEC-013/014/015 como enmienda AMD-002 y sustituyó la allowlist por rutas de
ESC-003 por una cadena de enmiendas aprobadas identificadas por commit. Comprobar esa cadena exige
el historial de git (`fa6231f` como ancestro): la procedencia no se puede verificar en un clon sin
el historial de desarrollo, y `test_esc003_allowlist_covers_the_real_executable_diff` falla fuera
de este repositorio. Además, tres textos del informe GNG-1 (`src/statistics/pilot_analysis.py`)
designaban la autoridad de decisión con un nombre propio en lugar de con su rol. ESC-004 se versiona
con el cierre de AMD-003.

### Alternativas consideradas

1. Implementar D8.2 tal cual: commits aprobados y `git diff` desde el ancestro.
2. Conservar la allowlist por rutas de ESC-003 (rechazada en ESC-004, H9).
3. Identificar cada estado aprobado por la huella de git (tree id o blob id) de las rutas
   ejecutables y registrarla fuera de esas rutas.

### Decisión

Decisión del autor (Marco García, 2026-12-05): alternativa 3.

- `artifacts/registry/approved_code_trees.json` (versionado con `git add -f`) guarda la cadena
  ordenada `P1-training` (`fa6231f`) → `ESC-003` (`0df91bf`, AMD-001) → `AMD-002` (`6c8309d`) →
  `AMD-003` (abierta, sin commit), con la huella de las siete rutas ejecutables de cada estado.
- `require_training_code_sha(expected)` mantiene la exigencia de worktree limpio y acepta `HEAD`
  si es `expected`, si sus huellas son idénticas a las de `expected` (cuando ese commit está en el
  clon) o si son idénticas a las de una entrada del registro situada en la posición de `expected` o
  después. `expected` se localiza por commit o, si está en el clon, por sus huellas. Aceptar código
  distinto para `fa6231f` sigue exigiendo ESC-003 RESUELTA.
- El registro está fuera de las rutas ejecutables: registrar un estado no lo altera, así que basta
  un commit (no hace falta el par C1/C2 de D8.3). Una enmienda abierta (commit `null`) se vuelve a
  registrar con cada lote hasta su sellado (D11), que fija su commit.
- Tests que sustituyen a D8.3 (a)–(d) y a `test_esc003_allowlist_covers_the_real_executable_diff`:
  (a) el código del worktree es el último estado registrado; (b) la cadena empieza en `fa6231f` y
  cada entrada está documentada (encabezado con su id; la de entrenamiento cita su commit);
  (c) con el historial disponible, cada commit registrado tiene las huellas registradas (sin
  historial, el test se omite); (d) un cambio de contenido en una ruta antes permitida se rechaza.
  Se añaden aceptación sin historial, orden de la cadena, decisión ESC-003 no resuelta y
  validación del registro. Ninguno depende de que `fa6231f` exista en el clon.

AMD-003, lote 1 (outcome-blind; sin efecto en ningún cálculo):

- `src/statistics/pilot_analysis.py`: el motivo de `HOLD-COST` (`recommendation_reason`) y dos
  frases de la plantilla del informe designan ahora el rol («scientific control»). Ningún código
  compara, ramifica ni persiste estos textos: solo se imprimen en `gng1_report.md`.
  `tests/unit/test_pilot_analysis.py` actualiza su aserción.
- `pyproject.toml`: `license` pasa de CC-BY-4.0 a MIT (solo metadatos). El código se publica con
  MIT y la documentación con CC BY 4.0 (`LICENSE`, `README.md`).
- `src/utils/provenance.py` y el registro, según lo anterior.

### Huellas registradas de AMD-003 (lote 1)

| Ruta | Huella de git | Respecto de AMD-002 |
|---|---|---|
| `src` | `a66e864aa5940372049dae9f0489e3e2656fc569` | cambia |
| `scripts` | `4bc50a98ebff8c801164b49c678547b4e4c61744` | igual |
| `configs` | `76630da29c4a7c474411612b48edc65e577a634e` | igual |
| `experiments` | `1e7881e3e226aefeac0cc8d9507ba893e971a434` | igual |
| `pyproject.toml` | `fbf1d28fd652dbf461df15c8b89bef93fb24c785` | cambia |
| `uv.lock` | `bf3b42574df8d3b28b40bca6c08f2fce3c061be1` | igual |
| `Makefile` | `44d80b635e0dfb300590f553e6b20c5f79fb5a3a` | igual |

### Validación

- **Análisis del piloto, antes y después del cambio.** `analyze_pilot_frame` y
  `render_gng1_report` se ejecutaron con el código de `6c8309d` y con el nuevo sobre las entradas
  sintéticas de `tests/unit/test_pilot_analysis.py`, en tres escenarios: la configuración del
  test; G6 fallido (`HOLD-COST`, que imprime el motivo modificado); y ridge + GBM con 200 réplicas
  bootstrap y 199 permutaciones. Las 21 tablas y los 747 valores escalares son idénticos
  (comparación exacta). Solo difieren los tres textos en el informe y el motivo de `HOLD-COST`.
- **Sin datos reales.** El análisis T18 lee `meta.parquet`, que contiene outcomes y todavía no
  existe; ensamblarlo o leerlo antes del sellado de AMD-003 rompería la frontera outcome-blind
  (ESC-004, D11). Como el cambio no toca ningún cálculo, el resultado sobre datos reales será
  idéntico salvo esos textos.
- **Puerta de procedencia.** En un clon limpio con el commit de este lote,
  `require_training_code_sha` devuelve `HEAD` para `fa6231f`, `0df91bf`, `c076b1a` y `6c8309d`. En
  el árbol exportado, inicializado como repositorio nuevo sin el historial de desarrollo
  (`fa6231f` ausente), devuelve `HEAD` para `fa6231f` y `6c8309d` y rechaza un SHA no registrado.
- **Suite.** Repositorio de desarrollo: 242 tests verdes; Ruff y mypy limpios. Árbol exportado en
  un repositorio nuevo: 241 tests verdes y 1 omitido (la comprobación de los commits registrados,
  que requiere el historial); Ruff y mypy limpios; huellas de código idénticas a las de desarrollo.
  En una primera ejecución del árbol exportado,
  `test_direct_script_help_resolves_project_imports[train_grid.py]` superó su límite de 30 s
  mientras Matplotlib construía su caché de fuentes; repetido tres veces pasó, igual que en la
  ejecución completa siguiente.

### Impactos y reversibilidad

- **Impacto científico:** ninguno; no cambia datos, modelos, perfiles, métricas ni gates.
- **Impacto de cómputo:** ninguno; los artefactos producidos siguen siendo válidos.
- **Tickets afectados:** B1 de AMD-003 (procedencia); el resto de AMD-003 (D1–D7, D9–D11) sigue
  pendiente y cada lote vuelve a registrar sus huellas.
- **Reversibilidad:** el cambio puede revertirse antes del sellado de AMD-003; desde entonces,
  cualquier cambio en las rutas ejecutables exige una enmienda registrada.

### Archivos

- `src/utils/provenance.py`
- `src/statistics/pilot_analysis.py`
- `pyproject.toml`
- `artifacts/registry/approved_code_trees.json`
- `tests/unit/test_provenance.py`
- `tests/unit/test_pilot_analysis.py`
- `LICENSE`
- `README.md`

## DEC-018 — AMD-003: implementación de ESC-004 y constantes FEATURES_V1 v1.1 recalculadas

- **Fecha (UTC):** 2026-12-05
- **Fase / ticket:** P1 / ESC-004 (D1–D7, D9–D11); AMD-003
- **Nivel:** 3 (gates de GNG-1, constantes de FROZEN-06, plan estadístico §5)
- **Responsable:** control científico (decisiones, ESC-004); ejecución delegada (implementación)
- **Escalamiento requerido:** no; implementa una escalación ya resuelta

### Contexto

ESC-004 (2026-09-01) resolvió, con evidencia exclusivamente outcome-blind, que varios elementos de
GNG-1 no podían evaluarse tal como estaban escritos:

- G6 y G2 fallaban por construcción;
- SI era idénticamente cero con las constantes provisionales;
- las celdas CDF conjuntas eran CDFs marginales;
- el mapeo GO/PIVOT-NEG no era una partición;
- el contrato de procedencia era por ruta.

Fijó reglas mecánicas (D1–D11) y valores pre-evaluados que sirven de test de regresión. AMD-003 es
el lote que las implementa, recalcula los valores sobre el snapshot de perfiles del 2026-07-21 y
los versiona antes de la fiabilidad oficial, de T15 FINAL y de cualquier lectura de outcomes.

### Decisión

Se implementan las reglas de ESC-004 en estos commits de la rama `amd-003`:

| Commit | Regla | Contenido |
|---|---|---|
| `d3099a7` | D8 (sustituida) | Procedencia por huella de árbol (DEC-017). |
| `8d66725` | D3, D5 | FEATURES_V1 v1.1.0: CDFs marginales umbral en M; sección `strata:`; features nombradas `feature_joint__b__strat__{si_q, pd_q, rho_jsd, quadrant_*}`; constantes por estrato generadas por regla. |
| `b8e3eaf` | D6 | `is_degenerate` en la fiabilidad; exclusión previa (degenerada o ICC < 0,70) materializada por `scripts/make_feature_exclusions.py`. |
| `8e21ac2` | D1, D2, D4, D7 | G6-piloto, G2 sobre el bloque conjunto no degenerado, anclas y knee por estrato, G3/G5/PIVOT-NEG y el orden del mapeo; agregación por inversa de varianza; guardas de predictores constantes. |
| `3386b1c` | D1, D3 | Controles T17: top features nombradas, segundos de familia B, preflight de presupuesto antes de usar GPU. |
| `f029425` | D9 | Modos numéricos `p1_legacy` y `strict`; captura de entorno por proceso; 208 capturas de entrenamiento reconstruidas. |
| `9a0fd2f` | D11 | `meta.parquet` solo tras T15 FINAL; guardas de lectores de outcomes; columnas constantes por estrato. |
| `e8cab57` | D10.1 | Baselines en el σ_mid del estrato; baseline escalar de disagreement funcional. |
| `7a74d54` | T21 | Curva de fiabilidad: ICC con k ∈ {8, 16, 32, 64} direcciones. |
| `817f571` | D10, D11 | Preflight outcome-blind de GNG-1 (`analyze.py --preflight-outcome-blind`); re-auditoría de novedad por consultas congeladas. |
| `8e6041f`, `eb8d5ec`, `7eae9f0` | D1, D6 | Correcciones halladas al recalcular (interpretaciones 16–18). |

### Valores recalculados

El recálculo se hizo en un worktree limpio en `7eae9f0`, con el snapshot de perfiles restaurado:

- registry: `runs.parquet` con sha256 `b3a38e05a2efc06c028496274ea966bf2520eef37e1abe8e6b3fe82a366104c4`;
- ledger de perfiles: `profile_runtime.jsonl` con sha256 `3e213b8379e5d3eacea3cb0a6dedff5f4e696fa4b148255e5883deeb5a3eb6e4`.

Solo se leyeron perfiles, registry, ledgers y capturas de entorno. No se abrió `meta.parquet`, ni
ningún `outcomes_*.parquet`, ni nada bajo LOCKBOX.

- **Constantes:** `scripts/fix_feature_constants.py` regenera `configs/FEATURES_V1_strata.json`
  byte a byte (sha256 del JSON `df6b5e3e4981eec8feb464403fe6abca9c6ae90c91dcb011a813f5ee4bc5a0ff`; spec_hash v1.1.0
  `a76b3abda3ce2ec18c6a3475785b6d6f64898909819755fe604c5dc1c28845e5`).

| Estrato | n | σ_mid | τ_d | ε sens. | τ sens. | knee | anclas |
|---|---|---|---|---|---|---|---|
| fmnist-cnn_small | 95 | 0,1 | 0,00392873 | 0,015964 | 0,00582904 | 0,3 | {1,0} |
| fmnist-mlp | 96 | 0,5 | 0,0124645 | 0,0610323 | 0,0157247 | 1,0 | ∅ |

- **Preflight:** `artifacts/metrics/gng1_preflight.md` (sha256 `d560127f6398e1efef8d56772a174800d2ed48d898271e2de254864f633827f0`). Sus 21
  comprobaciones de concordancia con los valores pre-evaluados de ESC-004 están dentro de
  tolerancia:
  - σ_mid, anclas y knee: exactos;
  - G1: mediana 0,9911 y proporción ≥ 0,8 de 0,8302, frente a 0,991 / 0,829 (±0,01);
  - tras la exclusión: CNN 0,9907 / 0,9449 y MLP 0,9951 / 0,9313;
  - bloque conjunto de v1.0: 0,9137 / 0,9118, frente a 0,914 / 0,912;
  - G2: CNN 18/21 y MLP 21/28 (±2);
  - G6-piloto: máximo 163,9 s; agregado de familia B 0,284 / 0,205, frente a 0,285 / 0,208 (±0,01);
  - PD_Q frente al q10 de JSD en σ_mid: Spearman 0,9989 / 0,9983 (≥ 0,99).
- **Fiabilidad previa** (`artifacts/metrics/preflight/reliability_preview.parquet`, sha256
  `23cb18ab4f3bca7621c91daf0d6d448f78ad6ca2fd996f82adec3a33e6f94411`):
  - 1.554 entradas, de ellas 453 degeneradas (CNN 209, MLP 244);
  - ICC < 0,70: CNN 60 y MLP 67, así que se excluyen 269 (CNN) y 311 (MLP);
  - features nombradas: SI_Q 0,998 / 0,991; PD_Q 0,998 / 0,998; ρ_JSD 0,840 / 0,777.

  Se calculó sin bootstrap de direcciones (`n_bootstrap=0`), que solo afecta a los errores estándar
  de las features y no al ICC. La vista previa de exclusiones está en
  `artifacts/metrics/preflight/pilot_feature_exclusions_preview.json` (sha256 `9050d6f578e9879fafbef5ea14f1cf091a926a9c7ca2fcdf72a56a9ef25b6fb0`).
- **Curva de fiabilidad** (`artifacts/metrics/preflight/reliability_curve.parquet`, sha256
  `33b8085778f4a99b7387317027779f1ff01360082bf065631514ed6b18eaff4d`, 60 modelos). Mediana del ICC no degenerado con k = 8 / 16 / 32 / 64:
  - CNN: 0,921 / 0,960 / 0,976 / 0,988;
  - MLP: 0,966 / 0,978 / 0,987 / 0,994.

  Con k = 64 reproduce la tabla previa exactamente (|ΔICC| = 0).
- **Tabla de features** v1.1 de los 207 perfiles: sha256 `d5b0bbc70e9f77dbebcb32e577e15648081164f3875ea2c300e54afba5d09024`. Es reproducible
  desde el snapshot y no se versiona.

### Interpretaciones de implementación

Estas lecturas completan lo que ESC-004 no especifica. Están pendientes de revisión.

1. **D3/D4:** las constantes por estrato están en `configs/FEATURES_V1_strata.json`, generado por
   regla, y entran en el spec_hash. Las anclas usan estadísticos agrupados sobre los perfiles. El
   knee es la mediana entre runs del primer σ con q50_run(ΔL) > 0,1.
2. **D3.3(ii):** en la forma umbral, un run sin soporte recibe el centinela 0 y un conteo de
   soporte (`sens__*_support`). P2 excluye esos runs y reporta cuántos son.
3. **D7.3:** G5 pre-knee usa solo features de familia B con σ < σ\*. Quedan fuera la familia A y
   los resúmenes multiescala.
4. **D7.4:** el margen del 10 % se aplica sobre el umbral de efecto (Δτ ≥ 0,055; |ρ| ≥ 0,165;
   razón G5 ≥ 0,55) y, en los umbrales superiores, como valor ≤ 0,9 × umbral. No se aplica a q ni
   a los intervalos.
5. **D7.1:** si G6-piloto falla, la etiqueta es HOLD-COST.
6. **D1:** G6-piloto exige segundos de perfil y de entrenamiento por run. Sin ellos, el análisis se
   detiene.
7. **D2:** la tabla «marginal» excluye las features degeneradas y usa las anclas del estrato. La
   tabla «literal» usa las anclas nominales {0,5; 1,0} y todas las features.
8. **D6.1:** una feature es degenerada si es constante (rtol 1e-12, atol 1e-14) en la matriz ICC
   30 × 3 o en los runs canónicos del estrato (réplica 0).
9. **D9.1:** `p1_legacy` fija el estado legado en lugar de dejar los flags como estén. Los
   controles con etiquetas aleatorias entrenan en modo determinista y perfilan en el mismo
   proceso.
10. **D9.3:** cada evento registra los flags vivos, el modo, el dispositivo, el driver y
    `producer_sha`. `producer_sha` vale `HEAD` o `HEAD+dirty`; `run_controls.py` exige además un
    árbol limpio.
11. **Capturas reconstruidas:** se leyó solo la primera línea de cada `train.jsonl`. Hay dos
    entornos de host con el mismo software (DEV-005).
12. **D10.1:** el σ_mid del estrato se aplica a todas las baselines evaluadas en σ_mid, no solo a
    las tres que se nombran: sharpness esperada, local entropy, volumen local, JSD, KL y
    disagreement. `baselines.sigma_mid` queda prohibido en la configuración.
13. El plan de reanudación remite a correcciones de código de una auditoría que no está en el
    repositorio. No se aplicó ninguna.
14. **Preflight C0:** la reserva de baselines es igual a (runs pendientes) × (segundos del primer
    run medido), o 60 s por run si no hay medición. Los runs ya hechos no se reservan, porque sus
    horas ya están en el registry.
15. **Contrato de la re-auditoría de novedad** (`configs/novelty_queries.yaml`,
    `scripts/novelty_audit.py`):
    - consultas, trabajos conocidos y regla de candidato están congelados;
    - un candidato es un resultado desconocido que contiene al menos un término de cada grupo;
    - se puede consultar la API de arXiv o reproducir un fixture `--offline`;
    - cada ejecución añade una sección fechada e idempotente a `docs/novelty_recheck.md`;
    - un candidato confirmado como hit directo abre una escalación.
16. **G6-piloto:** se mide sobre la población analizada, los 191 runs canónicos. Las filas de
    costo de T17 incluyen también los 16 runs `matched_loss`, que entrenan más. Con las 207 filas
    el agregado era 0,232 / 0,155; con los 191 es 0,284 / 0,205, como pre-evaluó ESC-004.
17. **Bloque conjunto de D6.3:** ESC-004 lo midió sobre las features conjuntas de v1.0. El
    informe da ese valor y, además, el del bloque v1.1 con las features estratificadas (0,9284 /
    0,9426).
18. **Fuente de los segundos de familia B:** el informe imprime la fuente que declaran las filas
    de costo (`half_of_canonical_ab_rows`, 512/1024 del tiempo A+B). Antes etiquetaba como
    medido todo valor presente.
19. **Exclusiones:** la lista que usa T18 (`artifacts/registry/pilot_feature_exclusions.json`)
    queda ligada por sha256 a la tabla de fiabilidad oficial. Se congela cuando esa tabla se
    produce, después de este sellado. Lo que se versiona ahora es la vista previa y su tabla, y
    la tabla oficial debe reproducir la mediana y la proporción del preflight con ±0,01.
20. **D10.3:** la restricción del claim de novedad y la nueva afirmación prohibida se registran en
    `docs/claims_matrix.md` y en la tabla de enmiendas de `docs/prereg_v1.md`. `RESEARCH_PLAN.md`
    v1.0 no se edita: su §2.5 ya acota la brecha a la distribución conjunta multiescala.

### Pendiente fuera de este lote

- La comparación con FSFP (D10.2) necesita el PDF de OpenReview `CgwJ12dkiT`.
- El re-perfil diagnóstico sin TF32 (D9.4) necesita GPU (DEV-005).
- El sellado externo: tag firmado, OpenTimestamps y depósito del bundle.

### Sellado

- AMD-003 queda sellada en el commit `4725ed5` (`4725ed56979e47874291ee12493868f8378f968f`), que
  contiene el código, los tests, los valores recalculados y esta documentación. Lo resuelto en
  ESC-004 (D1–D7, D9–D11, con D8 sustituida por DEC-017) queda implementado ahí.
- El commit siguiente solo registra ese id en la entrada AMD-003 de
  `artifacts/registry/approved_code_trees.json` y en la tabla de enmiendas de
  `docs/prereg_v1.md`. No toca rutas ejecutables, así que las huellas no cambian.
- Pendiente del autor: tag firmado `prereg-p1-amd003-2026-12-05`, sello OpenTimestamps y depósito
  del bundle público (Zenodo u OSF), con su sha256 anotado aquí.

### Huellas registradas de AMD-003 (final)

| Ruta | Huella de git | Respecto de AMD-002 |
|---|---|---|
| `src` | `2913a38d893473024cd10711c6a3c288629ee1b0` | cambia |
| `scripts` | `88d387d6af16b2e2753c875b358c359361ea2046` | cambia |
| `configs` | `84559421cdbfc09e71a1b8eb3f7b9844373f2e6c` | cambia |
| `experiments` | `1e7881e3e226aefeac0cc8d9507ba893e971a434` | igual |
| `pyproject.toml` | `fbf1d28fd652dbf461df15c8b89bef93fb24c785` | cambia |
| `uv.lock` | `bf3b42574df8d3b28b40bca6c08f2fce3c061be1` | igual |
| `Makefile` | `44d80b635e0dfb300590f553e6b20c5f79fb5a3a` | igual |

### Validación

- Suite de desarrollo: 299 tests verdes; Ruff y mypy limpios.
- Hay tests que fijan:
  - que el modo preflight no verifica T15 ni lee `meta.parquet` u outcomes;
  - G6 sobre la población analizada;
  - el bloque conjunto de v1.0;
  - la fuente declarada de los segundos de familia B;
  - la re-auditoría de novedad en modo offline.
- Concordancia con ESC-004: 21/21 comprobaciones dentro de tolerancia (ver Valores recalculados).

### Impactos y reversibilidad

- **Impacto científico:** cambian las definiciones operativas de G2, G5 y G6, el mapeo GNG-1, las
  constantes de SI/PD, la partición M/J y las baselines en σ_mid, todo antes de abrir outcomes.
  No cambian los estimandos E1–E4, los outcomes primarios, la rejilla de σ, n_δ = 64 ni la
  población 208/207.
- **Impacto de cómputo:** 0 GPU-h; todo se calculó en CPU sobre perfiles ya existentes.
- **Reversibilidad:** tras el sellado, cualquier cambio en las rutas ejecutables exige una nueva
  enmienda registrada.

### Archivos

- `configs/FEATURES_V1.yaml`, `configs/FEATURES_V1_strata.json`, `configs/novelty_queries.yaml`
- `src/loss_profiles/features_v1.py`, `src/statistics/pilot_analysis.py`,
  `src/statistics/gng1_preflight.py`, `src/statistics/feature_exclusions.py`,
  `src/statistics/reliability_curve.py`, `src/experiments/controls.py`,
  `src/functional_metrics/fused_eval.py`, `src/utils/environment.py`, `src/baselines/`
- `scripts/analyze.py`, `scripts/assemble_meta.py`, `scripts/compute_baselines.py`,
  `scripts/fix_feature_constants.py`, `scripts/make_feature_exclusions.py`,
  `scripts/novelty_audit.py`, `scripts/reliability_curve.py`
- `artifacts/metrics/gng1_preflight.md`, `artifacts/metrics/preflight/`
- `artifacts/registry/approved_code_trees.json`
- `environment/captures/`

## DEC-019 — P1 en pausa por falta de cómputo; documentación operativa del pod diferida

- **Fecha (UTC):** 2026-12-05
- **Fase / ticket:** P1 / cierre de AMD-003
- **Nivel:** 1 (orden de ejecución; no cambia la ciencia)
- **Responsable:** Marco García (decisión); ejecución delegada (implementación)
- **Escalamiento requerido:** no

### Contexto

Las fases siguientes de P1 (baselines, controles en GPU y el resto del pipeline del piloto)
necesitan una GPU alquilada, y ahora no hay fondos para ella. AMD-003 solo necesitaba CPU. Su
lote incluía actualizar los documentos operativos del pod: el playbook de P1, el runbook del pod
y los comandos P1 de `execution_manifest.yaml`.

### Decisión

Decisión del autor (Marco García, 2026-12-05):

- AMD-003 se sella con el código, los tests, los valores recalculados y la documentación
  científica (DEC-018, DEV-005 a DEV-008, enmiendas del preregistro, novedad, errata de ESC-001).
- La actualización de los documentos operativos del pod se difiere hasta reanudar P1, antes de
  volver a desplegar una GPU. Son cambios de documentación fuera de las rutas ejecutables, así que
  no requieren una enmienda nueva.
- Los pasos de CPU que vienen después del sellado (fiabilidad oficial, exclusiones congeladas y
  T15 FINAL) quedan para la reanudación.
- P1 queda en pausa. Ningún artefacto producido pierde validez.

### Impactos y reversibilidad

- **Impacto científico:** ninguno.
- **Impacto de cómputo:** ninguno; se consumieron 19,27 de 36 GPU-h.
- **Reversibilidad:** total. Se reanuda cuando haya cómputo.

### Ampliación (2026-12-06)

Decisión del autor (Marco García, 2026-12-06): el sellado externo de AMD-003 queda diferido. Eso
incluye el tag firmado `prereg-p1-amd003-2026-12-05`, el sello OpenTimestamps y el depósito en
Zenodo u OSF, y tampoco se publica nada por ahora. Mientras tanto, AMD-003 queda identificada por su
commit (`4725ed5`) y por las huellas registradas en `artifacts/registry/approved_code_trees.json`.
El sellado externo debe completarse antes de cualquier lectura de outcomes.

## DEC-020 — AMD-004: baselines de dos factores y de estabilidad funcional escalar (ESC-005)

- **Fecha (UTC):** 2026-12-06
- **Fase / ticket:** P1 / T11, T18, T21
- **Nivel:** 3 (baselines obligatorios y contrastes del plan estadístico)
- **Responsable:** Marco García (decisión); ejecución delegada (implementación)
- **Escalamiento requerido:** sí (ESC-005, resuelta)

### Contexto

La re-auditoría de novedad del 2026-12-06 (`docs/novelty_recheck.md`) y la comparación con FSFP
(`docs/related_work/fsfp_comparison.md`, que cierra ESC-004 D10.2) dejaron dos huecos en la
batería de baselines:

- el modelo escalar de dos factores de Cheng et al. (arXiv:2606.29043), el vecino metodológico
  más próximo, que combina una traza adaptativa del Hessiano a escala finita con una norma de
  función;
- una medida escalar de la magnitud del cambio de logits bajo perturbación de pesos, análoga a la
  logit variance del apéndice C.8 de FSFP (OpenReview `CgwJ12dkiT`). El flip rate de C.8 ya tenía
  análogo: `baseline_functional_disagreement_sigma_mid` (AMD-003).

Las baselines aún no se han calculado y no se ha leído ningún outcome, `meta.parquet` ni
contenido de LOCKBOX.

### Decisión

Decisión del autor (Marco García, 2026-12-06), que adopta la opción C de ESC-005 con sus cuatro
recomendaciones:

- **B2** gana `baseline_function_norm_probe` (‖Z·Π_c‖_F de los logits centrados por ejemplo
  sobre el probe canónico) y `baseline_adaptive_finite_trace_sigma_0p5`
  (E[L(w + σ·|w|⊙ε) − L(w)]/σ² con σ = 0,5, 64 direcciones sembradas por run y la pérdida de
  FROZEN-01 sobre `train_eval`).
- **B3** gana `baseline_functional_logit_l2_sigma_mid`: la media de `l2_logits` en el σ_mid del
  estrato, derivada de las filas del perfil, sin GPU.
- **Contrastes secundarios** C-2F (B1 + par de Cheng) y C-FS (B1 + estabilidad funcional escalar),
  cada uno frente a sí mismo más todas las features de FEATURES_V1 no excluidas. Se aplica BH
  sobre los 4 agregados del modelo primario. No entran en GNG-1 ni en P1–P3.
- **Descriptivo** del modelo de Cheng et al. sobre el accuracy gap: *Pareto contradiction rate* y
  R² dentro de muestra.
- **No se adoptan:** R_flat de FSFP (opción de baja prioridad), la λ_max a escala finita de Cheng
  et al., la logit variance exacta de C.8, la norma de Fisher-Rao y la relative flatness.
- **Afirmaciones prohibidas nuevas** en `docs/claims_matrix.md`.

### Efectos

- M y J condicionan en las nuevas baselines, así que el contraste M→J (P1) se vuelve más
  conservador. No cambian las definiciones de P1–P3 ni de E1–E4, los controles de E1, los gates
  G1, G2, G4 y G6, FEATURES_V1 v1.1.0 ni las exclusiones previas de features. Los valores de
  `artifacts/metrics/gng1_preflight.md` siguen vigentes.
- Las rutas 1a y 1b de G3 y G5 se calculan sobre la cadena ampliada.
- La simulación de potencia no cambia: depende de las dimensiones efectivas de los bloques.
- Coste: del orden de 0,2–0,3 GPU-h más en la fase de baselines del piloto, cuando se reanude
  (DEC-019).

### Implementación

- `src/baselines/two_factor.py` (nuevo), `src/baselines/scalar_stability.py` y
  `src/baselines/__init__.py`;
- `scripts/compute_baselines.py`;
- `src/statistics/pilot_analysis.py`;
- `tests/unit/test_baselines.py` y `tests/unit/test_pilot_analysis.py`;
- `docs/claims_matrix.md`, `docs/prereg_v1.md`, `docs/novelty_recheck.md`,
  `docs/related_work/fsfp_comparison.md` y `README.md`.

### Validación

- `ruff check`, `ruff format --check` y `mypy src`: sin incidencias.
- `pytest`: 306 tests pasan (2026-12-06, CPU).
- Tests nuevos: forma cerrada de la traza a escala finita en una pérdida cuadrática; semilla,
  restauración de parámetros, buffers y modo; invariancia de la norma de función al desplazar los
  logits de cada ejemplo; media de `l2_logits` en σ_mid; composición de los conjuntos C-2F y
  C-FS; p y q de BH en los agregados del modelo primario, IC sin p ni q en los de GBM, y
  determinismo; *Pareto contradiction rate* y R² descriptivo en casos conocidos.
- Revisión previa al sellado (2026-12-06): las filas agregadas de GBM de C-2F y C-FS llevaban
  p-valor, aunque ESC-005 D3 les asigna IC sin p ni q. `analyze_comparators` calcula ahora el
  p-valor solo en los agregados del modelo primario, y el test lo comprueba. Cambia la huella de
  `src` (antes `9df610b`).
- Huellas registradas de AMD-004 en `artifacts/registry/approved_code_trees.json` (finales;
  coinciden con las del commit sellado `b33b941`):

| Ruta | Huella de git | Respecto de AMD-003 |
|---|---|---|
| `src` | `bc3ac19318b717a2733f3084e6839b07bc5a4bad` | cambia |
| `scripts` | `9eeca3db9f4dfb1e2b175c06d54ed89155d1c6b3` | cambia |
| `configs` | `84559421cdbfc09e71a1b8eb3f7b9844373f2e6c` | igual |
| `experiments` | `1e7881e3e226aefeac0cc8d9507ba893e971a434` | igual |
| `pyproject.toml` | `fbf1d28fd652dbf461df15c8b89bef93fb24c785` | igual |
| `uv.lock` | `bf3b42574df8d3b28b40bca6c08f2fce3c061be1` | igual |
| `Makefile` | `44d80b635e0dfb300590f553e6b20c5f79fb5a3a` | igual |

### Sellado

- AMD-004 queda sellada en el commit `b33b941` (`b33b941d4c3a984a97c0ee9ad98fdc2ee4b8738e`), con la aprobación del
  autor del 2026-12-06 tras la revisión previa al sellado. Ese commit contiene la corrección de
  esa revisión; el resto del código, los tests y la documentación de la enmienda entraron en
  `c9fa45d`. Lo resuelto en ESC-005 (D1–D7) queda implementado en ese estado.
- El commit de sellado solo registra ese id en la entrada AMD-004 de
  `artifacts/registry/approved_code_trees.json` y en la tabla de enmiendas de
  `docs/prereg_v1.md`. No toca rutas ejecutables, así que las huellas no cambian.
- AMD-004 queda sellada antes de `compute_baselines.py`, de T15 FINAL y de `assemble_meta.py`,
  como exige ESC-005 D7.
- El sellado externo (tag firmado, OpenTimestamps y depósito del bundle público) sigue diferido
  (DEC-019, ampliación).
