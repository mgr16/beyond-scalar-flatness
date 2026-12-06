# Re-auditorías de novedad

> **Nota sobre los commits citados.** Los identificadores de commit de este documento (`6c8309d`) se
> refieren al repositorio de desarrollo del proyecto, que no es público. Ninguno tiene un árbol de
> código idéntico al publicado. La procedencia del código publicado se verifica por huella de git
> (tree hash) de las rutas ejecutables; ver `artifacts/registry/approved_code_trees.json`.

Registro de las comprobaciones de novedad del proyecto (RESEARCH_PLAN §2.1 y §2.5; T21). Un hit
directo es un trabajo que ya evalúa si la distribución conjunta multiescala de (ΔL, d_f) bajo
perturbación paramétrica aporta información predictiva incremental sobre generalización o
calibración. Si se confirma un hit directo, se abre una escalación antes de seguir.

Las re-auditorías posteriores las ejecuta `scripts/novelty_audit.py` con las consultas congeladas
en `configs/novelty_queries.yaml`. Cada ejecución añade aquí una sección fechada.

## 2026-09-01 (auditoría manual sobre `6c8309d`)

- **Resultado:** sin hit directo.
- **Trabajos cercanos (NEAR):**
  - OpenReview `CgwJ12dkiT`, «Prediction Stability as Function-Space Proxy» (semilla #10 del
    plan; TMLR, en revisión; revisión del 2026-08-22). Motiva la baseline escalar de
    disagreement funcional en σ_mid. La comparación exacta con su definición (FSFP) queda
    pendiente de leer el PDF.
  - arXiv:2605.05209 y la competición PGDL (arXiv:2012.07976). Por ellos queda prohibido el
    claim de ser los primeros en preregistrar o predeclarar una evaluación de medidas de
    generalización (`docs/claims_matrix.md`).
  - arXiv:2608.22361 y arXiv:2106.04765. Ninguno evalúa la distribución conjunta multiescala.
- **Consecuencia:** la brecha de §2.5 se mantiene, acotada a la distribución conjunta multiescala
  (ESC-004 D10.3).
