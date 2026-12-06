# Claims matrix

Estado: **pendiente de T25–T27**.

| ID | Afirmación | Fuerza permitida | Endpoint | Evidencia | Figura/tabla | Estado |
|---|---|---|---|---|---|---|

## Restricciones de novedad añadidas por enmienda (AMD-003, ESC-004 D10.3)

- La brecha defendible de `RESEARCH_PLAN.md` §2.5 se lee solo como «primera evaluación
  preregistrada de si la distribución conjunta multiescala de (ΔL, d_f) bajo perturbación
  paramétrica contiene información predictiva incremental…». No vale para la evaluación
  preregistrada de medidas de generalización en general.
- Afirmación prohibida añadida: «primeros en preregistrar o predeclarar una evaluación de medidas
  de generalización» (cf. arXiv:2605.05209 y la competición PGDL, arXiv:2012.07976).
- La re-auditoría de novedad de T21 (`docs/novelty_recheck.md`) puede eliminar la brecha. En ese
  caso, ningún claim de prioridad sobrevive.

## Restricciones de novedad añadidas por enmienda (AMD-004, ESC-005 D6)

- Afirmaciones prohibidas añadidas:
  - «primeros en medir ΔL y d_f bajo la misma perturbación paramétrica» (cf. OpenReview
    `CgwJ12dkiT`, apéndice C.8, que lo hace a una escala);
  - «primeros en mostrar que la escala de perturbación determina el poder explicativo de la
    sharpness» (cf. arXiv:2606.29043).
- La brecha defendible se lee como en AMD-003, precisando que lo nuevo es el perfil conjunto
  multiescala de (ΔL, d_f) evaluado como predictor incremental fuera de muestra frente a la
  batería de baselines, que incluye el modelo de dos factores de Cheng et al. y la estabilidad
  funcional escalar.
- La tabla §2.4 de `RESEARCH_PLAN.md` marca a arXiv:2606.29043 con «OOS ✓»; lo leído no lo
  respalda. El related work del manuscrito debe corregirlo.
