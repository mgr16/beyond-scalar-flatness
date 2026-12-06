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
  - OpenReview `CgwJ12dkiT` (TMLR, en revisión; revisión del 2026-08-22). La auditoría lo
    identificó con la semilla #10 del plan, «Prediction Stability as Function-Space Proxy», que
    el plan había marcado como no localizada el 2026-07-16. Motiva la baseline escalar de
    disagreement funcional en σ_mid. La comparación exacta con su definición (FSFP) queda
    pendiente de leer el PDF. *Actualización del 2026-12-06:* identificado con el PDF de
    OpenReview: *Prediction Stability as a Function-Space Proxy for Flat Minima* (FSFP), autores
    anónimos, en revisión en TMLR. El título que daba la auditoría era aproximado. Véase la
    sección del 2026-12-06.
  - arXiv:2605.05209 y la competición PGDL (arXiv:2012.07976). Por ellos queda prohibido el
    claim de ser los primeros en preregistrar o predeclarar una evaluación de medidas de
    generalización (`docs/claims_matrix.md`).
  - arXiv:2608.22361 y arXiv:2106.04765. Ninguno evalúa la distribución conjunta multiescala.
- **Consecuencia:** la brecha de §2.5 se mantiene, acotada a la distribución conjunta multiescala
  (ESC-004 D10.3).

## 2026-12-06 (comparación manual con tres trabajos cercanos, arXiv:2605.05209 y `CgwJ12dkiT`)

- **Método:** lectura de las páginas de arXiv y del texto HTML. De Cheng et al. y Mason-Williams et
  al. se leyó literalmente un 60–65 % del texto y el resto en resumen, así que lo que depende de
  ese resto queda sin verificar. El PDF de `CgwJ12dkiT` (45 páginas) se leyó completo.
  `configs/novelty_queries.yaml` no se modifica: sus
  `known_ids` no incluyen arXiv:2510.12451 ni arXiv:2302.07011, de modo que una re-auditoría
  automática puede devolverlos como candidatos. Esta sección ya los revisa.
- **Resultado:** sin hit directo. Medir el cambio de pérdida (ΔL) y el cambio funcional (d_f) bajo
  el mismo tipo de perturbación de pesos ya está hecho, a una sola escala y solo correlacionando las
  dos medidas entre sí (`CgwJ12dkiT`, apéndice C.8). Ninguno de estos trabajos construye el perfil
  conjunto multiescala de (ΔL, d_f), es decir, su distribución conjunta en varias escalas, ni lo
  evalúa como predictor incremental de la generalización fuera de muestra frente a una batería de
  baselines. Eso es lo que queda como aportación de BSF.

### arXiv:2606.29043 — Cheng, Zhang, Huang y Wang (2026), semilla #11

*How Far Can Sharpness and Complexity Jointly Explain Generalization?* (Michigan State
University; v1 del 2026-06-27; se leyó la v2 del 2026-10-21).

- **Solapamiento:**
  - Sharpness a escala finita con perturbación aleatoria, `trace(H)_fs = E[ΔL]/σ²`, con
    perturbación gaussiana escalada elemento a elemento por |w|. Es un pariente cercano de la
    expected sharpness de BSF en σ_mid (familia B, relativa por capa, con la misma norma esperada
    por capa).
  - Una versión adversarial de λ_max a escala finita, análoga a la sharpness de peor caso de BSF.
  - Hallazgo central: «la escala de perturbación importa mucho más que el estadístico del
    Hessiano», y las escalas grandes (σ ≥ 0,5) a menudo explican bastante más que las pequeñas
    (σ ≤ 0,1). Esto responde en parte, para la pérdida escalar, a la pregunta de BSF sobre la
    señal por escala.
  - Diseño: poblaciones que varían hiperparámetros dentro de una arquitectura y un dataset,
    filtro por pérdida de entrenamiento baja y la brecha de generalización como objetivo.
  - Complejidad en espacio de funciones: la «norma de función», ‖Z̃_w(D_ref)‖_F de los logits
    centrados por clase sobre un conjunto de referencia, sin perturbación.
- **Lo que queda como aportación de BSF:**
  - el cambio funcional bajo la misma perturbación y la distribución conjunta de (ΔL, d_f) en 8
    escalas (Cheng reduce cada medida a un escalar: media o máximo);
  - predicción fuera de muestra con CV anidada y la cadena B0→J (en lo leído, Cheng usa R² dentro
    de muestra y la «Pareto contradiction rate», sin validación cruzada);
  - fiabilidad por ICC, el ataque de simetrías, los controles negativos, la calibración como
    outcome y el preregistro.
- **Consecuencias:**
  - La tabla §2.4 de `RESEARCH_PLAN.md` marca a este trabajo con «OOS ✓», y lo leído no lo
    respalda. Se corregirá en el related work del manuscrito; el plan v1.0 no se edita.
  - La parte marginal de «multiescala» pierde novedad. El claim «primeros en multiescala» ya
    estaba prohibido.
  - Pendiente de decidir, en una enmienda outcome-blind antes de leer outcomes, si se añaden
    como baselines la norma de función y la traza adaptativa a escala finita con σ = 0,5,
    junto con un conjunto comparador de dos factores.

### arXiv:2510.12451 — Mason-Williams, Mason-Williams y Yannakoudakis (2025)

*A Function-Centric Perspective on Flat and Sharp Minima* (King's College London, Queen Mary
University of London e Imperial College London; aceptado en TMLR, foro de OpenReview
`LV1ffpXXeV`; se leyó la v3 del 2026-10-11).

- **Solapamiento:**
  - Combina sharpness con fiabilidad funcional. La sharpness se mide como SAM-sharpness (media de
    |ΔL|/ρ en 100 perturbaciones aleatorias a radio fijo), norma de Fisher-Rao y relative
    flatness.
    La fiabilidad, como ECE, disagreement top-1 y robustez a corrupciones.
  - Resultado: la regularización (weight decay, aumentación, SAM) produce mínimos más afilados
    que pueden coincidir con mejor generalización, calibración y consistencia funcional. Por eso
    BSF usa tests bilaterales e incluye en B0 los regularizadores de su rejilla (weight decay,
    label smoothing y aumentación).
- **Lo que queda como aportación de BSF:**
  - Su disagreement compara modelos entre sí, no la red antes y después de perturbar sus pesos,
    y no se mide junto con ΔL bajo la misma perturbación.
  - Usan un solo radio, salvo un barrido de ρ en una configuración, y reportan medias ± SEM.
  - Contrastan regularizadores con tests de Wilcoxon emparejados; no hay modelo predictivo ni
    baseline de hiperparámetros.
- **Consecuencia:** no hace falta un baseline nuevo. La norma de Fisher-Rao y la relative flatness
  no están en la batería de BSF y quedan como posibles baselines de menor prioridad.

### arXiv:2302.07011 — Andriushchenko, Croce, Müller, Hein y Flammarion (2023)

*A Modern Look at the Relationship between Sharpness and Generalization* (ICML 2023; EPFL y
Universidad de Tübingen).

- **Solapamiento:**
  - Sharpness adaptativa invariante a reparametrizaciones multiplicativas, de caso medio y de peor
    caso, con varios radios en el apéndice.
  - τ de Kendall dentro de una misma superficie de pérdida.
  - Conclusiones: la sharpness sigue más al learning rate que a la generalización, y la medida
    adecuada depende de los datos.
  - BSF ya incluye esta línea en B2, con la sharpness de peor caso absoluta y adaptativa a
    ρ ∈ {0,01; 0,05}. Es una variante ℓ2 con 3 pasos de ascenso, no su versión ℓ∞ con Auto-PGD,
    y no debe presentarse como réplica.
- **Lo que queda como aportación de BSF:**
  - Su sharpness es solo pérdida; no miden el cambio funcional bajo perturbación.
  - Se quedan en correlaciones, sin modelo predictivo fuera de muestra.
  - La cadena B0→J responde directamente a su objeción: comprueba si la geometría aporta algo
    más allá de hiperparámetros como el learning rate.

### arXiv:2605.05209 — Bennett (2026)

*Are Flat Minima an Illusion?* (Australian National University; se leyó la v2 del 2026-07-26;
enviado a JMLR).

- **Qué es:**
  - Propone un «joint completion score»: con la representación penúltima congelada, mide si un
    clasificador afín puede cumplir paquetes de etiquetas muestreados.
  - Lo evalúa en cohortes predeclaradas de 100 MLPs (MNIST, Fashion-MNIST y un control con
    etiquetas aleatorias), con las medidas de entrenamiento selladas antes de cargar el test.
  - Tiene baselines de traza del Hessiano, relative flatness, margen espectral y norma de pesos.
- **Solapamiento:** la evaluación predeclarada y el piloto en Fashion-MNIST. Confirma la
  afirmación ya prohibida en `docs/claims_matrix.md`: BSF no puede decir que sea el primero en
  preregistrar o predeclarar una evaluación de medidas de generalización.
- **Lo que queda como aportación de BSF:** Bennett no perturba pesos ni mide ΔL ni el cambio
  funcional bajo perturbación, en ninguna escala.
- **No es `CgwJ12dkiT`:** no tiene id de OpenReview, está enviado a JMLR y no propone ninguna medida
  de estabilidad de predicciones.

### OpenReview `CgwJ12dkiT` — autores anónimos (en revisión en TMLR), semilla #10

*Prediction Stability as a Function-Space Proxy for Flat Minima* (FSFP). Revisión doble ciego;
PDF de 45 páginas obtenido de OpenReview el 2026-12-06. La comparación detallada con la batería
de BSF está en `docs/related_work/fsfp_comparison.md` (ESC-004 D10.2).

- **Qué es:**
  - FSFP es un regularizador de entrenamiento. En cada paso añade ruido gaussiano a los logits del
    mini-batch (ε = 0,1 por defecto, T = 20 ensayos), elige el ensayo con menos cambios de
    predicción y penaliza R_flat, la correlación máxima, entre clases, entre ese ruido y las
    probabilidades predichas. La pérdida es CE + λ·R_flat, con λ ∈ {0,3; 0,5}.
  - Perturba logits, no pesos, y a una sola escala.
  - Experimentos: ResNet-18 y ResNet-50 en CIFAR-100 sin aumentación (5 semillas por método),
    comparando FSFP con SGD y SAM, más comprobaciones en CIFAR-10, VGG11-BN y WRN-16-4.
  - No predice la generalización ni reclama mejora de calibración: dice expresamente que la ECE no
    mejora. En §3.3 enuncia como hipótesis que la estabilidad de las predicciones sirve también de
    predictor de generalización, pero no lo evalúa.
- **Lo más cercano a BSF (apéndice C.8):**
  - 30 ResNet-18 en CIFAR-10 con SGD sin aumentación (5 learning rates × 3 batch sizes × 2
    semillas).
  - Por modelo: sharpness normalizada (máximo, sobre 50 perturbaciones de pesos con escala
    adaptativa por tensor y ε = 0,01, del aumento relativo de la pérdida) y dos indicadores de
    estabilidad funcional «bajo el mismo estilo» de perturbación de pesos: la tasa media de cambio
    de predicción (flip rate) y la diferencia cuadrática media de logits («logit variance»),
    medidas en hasta 10 lotes de test.
  - Solo correlaciona esas medidas entre sí (Pearson r = 0,506 con el flip rate y 0,695 con la
    logit variance; Spearman 0,402 y 0,685). No las relaciona con la generalización, aunque la
    tabla 40 lista la accuracy de test, ni conserva distribuciones. El texto no dice si ΔL y d_f
    usan las mismas extracciones de ruido.
- **Consecuencias:**
  - Se corrige la afirmación de que ningún trabajo mide ΔL y d_f bajo la misma perturbación de
    pesos (véase el resultado de esta sección). Queda como afirmación prohibida «primeros en medir
    ΔL y d_f bajo la misma perturbación paramétrica», añadida a `docs/claims_matrix.md` por la
    enmienda AMD-004 (DEC-020).
  - El flip rate ya tiene análogo escalar en B3: `baseline_functional_disagreement_sigma_mid`
    (AMD-003), en el σ_mid de cada estrato y sobre el probe canónico.
  - La logit variance no lo tenía. Los perfiles guardan `l2_logits` en cada escala y entra en M
    como resumen marginal, pero no había un baseline escalar. AMD-004 (DEC-020) añade a B3 la
    media de `l2_logits` en σ_mid; R_flat queda como opción de baja prioridad.

### Consecuencia para la batería

AMD-004 (DEC-020), outcome-blind, añade a B2 el par de dos factores de Cheng et al. y a B3 la media
de `l2_logits` en σ_mid, y define dos contrastes secundarios frente a las features del perfil.
