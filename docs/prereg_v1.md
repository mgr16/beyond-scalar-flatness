# Preregistration v1

> **Nota sobre los commits citados.** Los identificadores de commit de este documento (`0df91bf`,
> `6c8309d`, `4725ed5`) se refieren al repositorio de desarrollo del proyecto, que no es público.
> Tienen un árbol de código idéntico al publicado: `4725ed5` (huellas de git: `src`
> `2913a38d893473024cd10711c6a3c288629ee1b0`, `scripts` `88d387d6af16b2e2753c875b358c359361ea2046`,
> `configs` `84559421cdbfc09e71a1b8eb3f7b9844373f2e6c`, `experiments`
> `1e7881e3e226aefeac0cc8d9507ba893e971a434`, `pyproject.toml`
> `fbf1d28fd652dbf461df15c8b89bef93fb24c785`, `uv.lock` `bf3b42574df8d3b28b40bca6c08f2fce3c061be1`,
> `Makefile` `44d80b635e0dfb300590f553e6b20c5f79fb5a3a`). La procedencia del código publicado se
> verifica por huella de git (tree hash) de las rutas ejecutables; ver
> `artifacts/registry/approved_code_trees.json`.

Estado: **pendiente de T21 / GNG-2**.

Este archivo se congelará usando únicamente DEV y contendrá endpoints, umbrales, tamaño muestral,
exclusiones y la versión definitiva de `FEATURES_V1`. Hasta entonces, las decisiones científicas
vigentes son exclusivamente las de `RESEARCH_PLAN.md` y las enmiendas outcome-blind registradas
abajo.

## Enmiendas registradas antes de leer outcomes

Cada enmienda identifica su código por commit y por las huellas de git de las rutas ejecutables
(`artifacts/registry/approved_code_trees.json`, DEC-017). Ninguna se decidió con acceso a
outcomes: hasta la fecha no existen `meta.parquet`, `outcomes_*.parquet` leídos por el análisis
ni `gng1_report.md`.

| Id | Commit | Fecha (UTC) | Prueba de timestamp | Qué cambió | Por qué es outcome-blind |
|---|---|---|---|---|---|
| AMD-001 (ESC-003) | `0df91bf` | 2026-07-18 | historial de git del repositorio de desarrollo | Regla de exclusión de runs persistentemente fallidos (pérdida no finita reproducida); manifiesto `artifacts/registry/pilot_exclusions.json` con `7d75337141f237cc`; población elegible 207 de 208. | La divergencia es una señal de tiempo de entrenamiento; se decidió con checkpoints y logs, sin ningún outcome. |
| AMD-002 (DEC-013/014/015) | `6c8309d` | 2026-07-21 | historial de git del repositorio de desarrollo | Baselines con perfiles ICC y réplica canónica; muestra de simetrías por estrato; contabilidad de baselines por ledger. | No altera artefactos producidos; decidida antes de calcular baselines u outcomes. |
| AMD-003 (ESC-004; DEC-017, DEC-018) | `4725ed5` | 2026-12-05 | pendiente: tag firmado + OpenTimestamps + depósito | G6-piloto, G2 en el bloque conjunto, mapeo GNG-1 (G3/G5/PIVOT-NEG), FEATURES_V1 v1.1.0 (constantes por estrato, SI/PD cuantil, CDFs marginales en M), exclusión previa de features (degeneradas o ICC < 0,70), protocolo numérico, baselines en σ_mid del estrato, procedencia por huella de árbol, restricción del claim de novedad. | Toda la evidencia viene de perfiles, registry, ledgers de tiempo y capturas de entorno; valores recalculados en `artifacts/metrics/gng1_preflight.md` sin leer `meta.parquet`, outcomes ni LOCKBOX. |
