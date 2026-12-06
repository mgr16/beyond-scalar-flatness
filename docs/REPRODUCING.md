# Reproducing BSF

Estado: **andamiaje; la auditoría completa corresponde a T28**.

## Bootstrap

```bash
make setup
make test
```

Las versiones de plataforma, acelerador y paquetes de cada ejecución deben capturarse bajo
`environment/captures/` y enlazarse desde el registry. Los comandos, tiempos y hashes de la
auditoría limpia se añadirán aquí antes del release.

El runtime canónico del piloto usa Python 3.11 o posterior, PyTorch 2.8.0, torchvision 0.23.0 y
los wheels oficiales de PyTorch para CUDA 12.8 en Linux. `uv sync --frozen --all-groups`
selecciona esa variante mediante el índice `pytorch-cu128` condicionado por plataforma en
`pyproject.toml`; macOS usa PyPI para las mismas versiones del framework. La captura por run del
driver, GPU y grafo completo de paquetes sigue siendo obligatoria.

## Plataforma de referencia del piloto P1

- Entrenamiento y perfiles: RTX 4090 (dos hosts con el mismo software; DEV-005), Python 3.12.3,
  `torch 2.8.0+cu128`. Capturas por run en `environment/captures/` (índice `INDEX.json`).
- Modo numérico de los perfiles P1 (`p1_legacy`, `src/functional_metrics/fused_eval.py`):
  - TF32 activo en convoluciones cuDNN y TF32 inactivo en matmul;
  - `float32_matmul_precision="highest"`;
  - sin algoritmos deterministas forzados.

  Coincide con los valores por defecto de PyTorch 2.8.0.
- Las baselines usan el modo `strict`: algoritmos deterministas, cuDNN determinista y sin TF32.
- Cada evento de ledger nuevo registra los flags numéricos, el dispositivo, el driver y el commit
  productor.

## Recálculo outcome-blind de las constantes y del preflight de GNG-1

Con los perfiles del piloto restaurados bajo `artifacts/`, que no se versionan, y desde un árbol
limpio:

```bash
.venv/bin/python scripts/fix_feature_constants.py --out /tmp/FEATURES_V1_strata.json
cmp /tmp/FEATURES_V1_strata.json configs/FEATURES_V1_strata.json
.venv/bin/python scripts/make_feature_exclusions.py \
  --reliability artifacts/metrics/preflight/reliability_preview.parquet \
  --out artifacts/metrics/preflight/pilot_feature_exclusions_preview.json
.venv/bin/python scripts/analyze.py --phase pilot --preflight-outcome-blind \
  --features artifacts/metrics/preflight/features_v11.parquet \
  --reliability artifacts/metrics/preflight/reliability_preview.parquet
.venv/bin/python scripts/reliability_curve.py \
  --out artifacts/metrics/preflight/reliability_curve.parquet \
  --reliability artifacts/metrics/preflight/reliability_preview.parquet
```

El modo `--preflight-outcome-blind` nunca lee `meta.parquet` ni outcomes. Si falta la tabla de
features, la extrae de los perfiles.

La tabla de fiabilidad previa es `build_reliability_table` (`src/experiments/controls.py`)
calculada sobre los 30 modelos ICC de cada estrato con `n_bootstrap=0`. El bootstrap solo estima
errores estándar y no afecta al ICC. La tabla oficial la produce
`scripts/run_controls.py --reliability-only`, y de ella salen las exclusiones congeladas de T18.

Tolerancias frente a los valores pre-evaluados (ESC-004):

| Magnitud | Tolerancia |
|---|---|
| σ_mid, anclas y knee | exactas |
| Constantes por estrato | byte a byte |
| Mediana y proporción ≥ 0,8 de G1 (también tras la exclusión) | ±0,01 |
| Pares de G2 | ±2 |
| Agregado de familia B de G6-piloto | ±0,01 |
| Spearman de PD_Q frente al q10 de JSD | ≥ 0,99 |
