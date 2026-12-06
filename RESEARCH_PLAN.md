# Beyond Scalar Flatness — Plan de investigación canónico v1.0

**Proyecto:** Multiscale Joint Loss–Function Stability Profiles (código: BSF)
**Fecha de congelación del plan:** 2026-07-16
**Gobernanza:** control científico por escalamiento y ejecución delegada por niveles (§7.4)
**Entregable mínimo obligatorio:** preprint completo, compilable y listo para arXiv + repositorio reproducible, **independientemente del signo del resultado**.

**Definición de "done" (congelada):** Existe un manuscrito científico completo, reproducible, compilable y listo para arXiv, cuyas afirmaciones sobreviven una auditoría metodológica, estadística y de reproducibilidad, incluso si los resultados son negativos, condicionales o refutan la hipótesis inicial.

---

## 1. Executive verdict

**¿Vale la pena?** Sí, con alcance calibrado. No como descubrimiento de una ley universal de generalización (la literatura 2020–2026 hace esa meta inverosímil), sino como **estudio de metrología**: construir el instrumento (perfil conjunto multiescala), medir su fiabilidad, auditar su fragilidad y cuantificar su información incremental fuera de muestra contra la batería de métricas existente. Ese producto es publicable en cualquier rama del resultado.

**Novedad residual (auditada 2026-07-16):** ninguna publicación localizada combina simultáneamente (i) perturbación paramétrica a múltiples escalas, (ii) medición conjunta de ΔL y cambio funcional d_f, (iii) retención de la distribución conjunta (no dos escalares), (iv) evaluación predictiva incremental fuera de muestra contra batería fuerte, (v) auditoría de reparametrización y (vi) protocolo de transferencia congelado. Las piezas sueltas existen todas. Los dos vecinos más próximos: arXiv:2606.29043 (poder explicativo conjunto de sharpness+complejidad, pero combina dos *escalares*) y arXiv:2502.02407 (Functional-SAM: descompone sharpness en parte logit vs parte funcional, pero como *optimizador*, no como instrumento predictivo). Nuestra frontera: convertir esa descomposición en un instrumento de medida distribucional y auditarlo. Es una brecha real pero **estrecha e integrativa**; el riesgo de solapamiento sobrevenido es medio-alto (campo muy activo) → gate de re-auditoría de novedad antes del freeze.

**Riesgo principal:** (1) que la información incremental sobre {hiperparámetros + train loss + margen + estabilidad funcional uniescala} sea ≈ 0 — mitigado porque el diseño convierte ese resultado en la contribución ("auditoría negativa preregistrada"); (2) inestabilidad Monte Carlo / dependencia de parametrización — mitigado con gates de fiabilidad y ataque de simetrías; (3) erosión de novedad durante la ejecución — mitigado con re-auditoría scripted + protocolo de escalamiento.

**Recomendación: GO condicional.** Ejecutar Fase 0 + piloto (Fase 1) con gates duros antes de autorizar el estudio principal. Presupuesto de referencia: una GPU de consumo (~200 GPU-h, ~10 semanas). El preprint se produce en todas las ramas; los gates deciden **escala y claims**, no la existencia del paper.

---

## 2. Novelty audit

### 2.1 Búsqueda realizada

- **Fecha:** 2026-07-16. **Herramienta:** búsqueda web (índice Google) sobre arXiv, OpenReview, ICML/ICLR virtual sites, npj Artificial Intelligence, agregadores (alphaXiv, aimodels).
- **Consultas (12):** títulos exactos y IDs de las 16 semillas; y ataques directos: `joint distribution "loss change" "function change" weight perturbations multiple scales predicting generalization`; `prediction stability function-space proxy flat minima`; `weight perturbation output change generalization measure multiscale`; variantes con años 2025–2026.
- **Limitación declarada:** la búsqueda no es exhaustiva (no se consultó Semantic Scholar API ni listados completos mensuales de arXiv). **Mitigación:** T21 incluye re-auditoría scripted (consultas congeladas en `configs/novelty_queries.yaml`) inmediatamente antes del freeze de métricas y antes del envío; hit directo → escalamiento ESC (nivel 3).

### 2.2 Verificación de semillas

Las 16 semillas iniciales **existen y están correctamente descritas**, con una excepción:

| # | Trabajo | Estado verificado |
|---|---|---|
| 1 | Entropy-SGD (1611.01838) | ✓ ICLR 2017. Local entropy vía Langevin. |
| 2 | Sharp Minima Can Generalize (1703.04933) | ✓ ICML 2017. No-invariancia bajo reparametrización. |
| 3 | Why Flatness Does/Doesn't Correlate (2103.06219) | ✓ Grupo Louis. Fragilidad + visión función-probabilística. |
| 4 | Beyond the Quadratic Approximation (2204.11326) | ✓ Estructura multiescala cerca de mínimos. |
| 5 | Deep Networks on Toroids (2202.03038) | ✓ ICML 2022. Eliminación de simetrías. |
| 6 | Loss Landscapes Are All You Need (ICLR 2023) | ✓ Volume hypothesis fuerte (guess-and-check). |
| 7 | Estimating Probability of Sampling a Trained NN (2501.18812) | ✓ Scherlis & Belrose, ene-2025 (v2 abr-2025). Volumen local con importance sampling con gradiente; vecindarios sobreajustados son más pequeños. |
| 8 | Avoiding Spurious Sharpness Minimization / Functional-SAM (2502.02407) | ✓ ICML 2025. Descompone reducción de sharpness en camino "logit" vs camino "funcional"; en NLP domina el logit (espurio). **Ancla conceptual del cuadrante ΔL alto / d_f bajo.** |
| 9 | High-entropy Advantage (2503.13145) | ✓ mar-2025; versión de revista en npj Artificial Intelligence. Wang–Landau; ventaja entrópica mayor en redes estrechas. |
| 10 | Prediction Stability as Function-Space Proxy (OpenReview 2026) | **✗ NO LOCALIZADA.** Tratar como no verificada/en revisión. No basar decisiones en ella; el baseline "estabilidad funcional escalar" se implementa como reproducción genérica (E[d_f] a una escala), no como réplica de ese paper. Debe re-buscarse en T21. |
| 11 | Sharpness+Complexity Jointly (2606.29043) | ✓ jun-2026, Cheng/Zhang/Huang/Wang (MSU). Regresión y análisis de Pareto del poder explicativo conjunto de dos factores escalares, con variantes función-espacio. **Vecino metodológico más próximo.** |
| 12 | Revisiting the Volume Hypothesis (2606.31282) | ✓ jul-2026, Pakman/Kreimer/Berchenko. Replica-Exchange Wang–Landau; la ventaja del gradiente sobre muestreo aleatorio decae con el tamaño del dataset. **Motiva incluir n_train como modulador (H3).** |
| 13 | Position: Many Generalization Measures Are Fragile (2510.18934) | ✓ Zhang & Louis, oct-2025. Pide auditorías explícitas de fragilidad → adoptamos su protocolo como requisito. |
| 14 | Fantastic Generalization Measures (1912.02178) | ✓ ICLR 2020. Precedente de comparación masiva controlada. |
| 15 | Landscaper (2602.07135) | ✓ feb-2026. TDA multidimensional; baseline conceptual, no reimplementar (fuera de alcance MVP). |
| 16 | Decision Boundary Volume (2603.14768) | ✓ mar-2026. Volumen tubular en *input space* — distinguir explícitamente en related work. |

### 2.3 Trabajo adicional relevante encontrado o conocido (obligatorio en related work)

- **A Function-Centric Perspective on Flat and Sharp Minima (2510.12451, oct-2025):** mínimos más *sharp* bajo regularización coinciden con mejor generalización/calibración/"functional consistency". **Implica tests bilaterales: el signo de la asociación no puede presuponerse.**
- **A Modern Look at Sharpness and Generalization (2302.07011, ICML 2023, Andriushchenko et al.):** sharpness correlaciona mal a gran escala — crítica de referencia.
- **In Search of Robust Measures of Generalization (2010.11924, NeurIPS 2020, Dziugaite et al.):** evaluación por ambientes — ancestro directo de nuestro protocolo leave-one-group-out.
- **Stronger Generalization Bounds via Noise Stability (1802.05296, Arora et al. 2018):** perturbación + cambio de salida como ingrediente de compresión — prior art del marginal d_f.
- **Sensitivity and Generalization (1802.08760, Novak et al. 2018):** sensibilidad en *input space* — distinguir.
- **Deep Ensembles: A Loss Landscape Perspective (1912.02757, Fort et al. 2019):** diversidad funcional vs pérdida — prior art conceptual del cuadrante ΔL bajo / d_f alto.
- **Relative Flatness / reparameterization-invariant flatness (2001.00939; 1912.00058):** medidas invariantes escalares.
- **Local Learning Coefficient / SLT (2308.12108, Lau et al.):** complejidad vía muestreo local de ΔL a temperatura — prior art del marginal ΔL multiescala.
- **Formalizing Robustness to Weight Perturbations (2103.02200); Revisiting Random Weight Perturbation (2404.00357); Adversarial Weight Perturbation (2004.05884):** perturbaciones de pesos como método de entrenamiento/teoría, no como instrumento predictivo distribucional.
- Clásicos: Keskar (1609.04836), SAM (2010.01412), ASAM, PAC-Bayes no vacuo (1703.11008), Neyshabur (1706.08947), visualización filter-normalized (1712.09913).

### 2.4 Tabla trabajo previo vs propuesta

Columnas: **Pθ** perturba parámetros · **MS** multiescala · **ΔL** mide pérdida · **d_f** mide función · **JD** retiene distribución conjunta · **OOS** predicción fuera de muestra de generalización · **BB** batería de baselines fuerte · **RA** auditoría de reparametrización · **TR** transferencia entre arquitecturas/datasets.

| Trabajo | Pθ | MS | ΔL | d_f | JD | OOS | BB | RA | TR |
|---|---|---|---|---|---|---|---|---|---|
| Entropy-SGD | ✓ | parcial (β) | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| Fantastic Measures (1912.02178) | ✓ | ✗ (1 escala) | ✓ | ✗ | ✗ | parcial | ✓✓ | ✗ | parcial |
| Dziugaite robust measures | ✓ | ✗ | ✓ | ✗ | ✗ | ✓ (ambientes) | ✓ | ✗ | ✓ |
| Multiscale structure (2204.11326) | ✓ | ✓ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| Arora noise stability | ✓ | ✗ | ✗ | ✓ | ✗ | bounds | ✗ | ✗ | ✗ |
| Fort deep ensembles | ✗ (multi-run) | ✗ | ✓ | ✓ | informal | ✗ | ✗ | ✗ | ✗ |
| Local volume (2501.18812) | ✓ | ✗ | ✓ (umbral KL) | parcial | ✗ | ✗ | ✗ | ✗ | ✗ |
| Functional-SAM (2502.02407) | ✓ | ✗ | ✓ | ✓ | descomposición, no distribución | ✗ (optimizador) | ✗ | ✗ | ✗ |
| High-entropy (2503.13145) | ✓ (global WL) | ✗ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| Function-centric (2510.12451) | ✓ | ✗ | ✓ | ✓ (consistencia) | ✗ | ✗ | parcial | ✗ | ✗ |
| Sharpness+Complexity (2606.29043) | ✓ | ✗ | ✓ | parcial (variantes f-space) | ✗ (2 escalares) | ✓ | ✓ | parcial | parcial |
| Volume hypothesis revisited (2606.31282) | ✓ (WL) | ✗ | ✓ | ✗ | ✓ (train/test DOS) | ✗ | ✗ | ✗ | parcial |
| LLC (2308.12108) | ✓ | parcial (β) | ✓ | ✗ | ✗ | parcial | ✗ | ✓ (SLT) | ✗ |
| **BSF (propuesta)** | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |

### 2.5 Brecha defendible y claims prohibidos

**Brecha defendible (si la re-auditoría en T21 no la elimina):** "Primera evaluación preregistrada de si la *distribución conjunta multiescala* de (ΔL, d_f) bajo perturbación paramétrica contiene información predictiva incremental y transferible sobre generalización y calibración, con auditoría de fiabilidad Monte Carlo, fragilidad ante reparametrización y suficiencia de resúmenes compactos."

**Afirmaciones que NO deben hacerse:** primeros en perturbar pesos; primeros en medir estabilidad funcional; primeros en multiescala; que flatness (no) explica la generalización en general; invariancia de la métrica sin demostración experimental; cualquier lectura causal; que el perfil "explica" la generalización (solo poder predictivo incremental); superioridad sobre Wang–Landau/volumen global (no se compara compute-matched).

Fuentes clave: [2606.31282](https://arxiv.org/abs/2606.31282v1) · [2606.29043](https://arxiv.org/pdf/2606.29043) · [2501.18812](https://arxiv.org/abs/2501.18812) · [2502.02407](https://arxiv.org/abs/2502.02407) · [2503.13145](https://arxiv.org/abs/2503.13145) · [2510.18934](https://arxiv.org/abs/2510.18934) · [2602.07135](https://arxiv.org/abs/2602.07135) · [2603.14768](https://arxiv.org/abs/2603.14768) · [2510.12451](https://arxiv.org/abs/2510.12451)

---

## 3. Research specification

### 3.1 Pregunta

Para una población de redes entrenadas {θ*_i}, ¿las features derivadas del perfil conjunto multiescala F_i(σ, ε, τ) = P_{δ~q_{σ,M}}[ΔL_i(δ) ≤ ε ∧ d_f,i(δ) ≤ τ] mejoran, fuera de muestra, la predicción de (a) generalization gap y (b) calibración, una vez controladas las métricas escalares conocidas — y en qué regímenes, con qué transferencia, con qué compresión suficiente y a qué costo?

### 3.2 Estimandos (congelados)

Sea `gap_i` = train_acc(clean labels del propio run) − test_acc; análogos para NLL y ECE. Features estandarizadas dentro de estrato s = (dataset × arquitectura).

- **E1 (asociación incremental):** ρ_parcial de Spearman entre feature j y gap, condicionando en B1 = {train loss, train acc, margen, log‖θ‖₂, log #params, n_train, label_noise}, dentro de estrato, con IC bootstrap por clúster (clúster = celda de hiperparámetros).
- **E2 (mejora predictiva OOS, PRIMARIO):** Δτ_b = E[τ_b(ŷ_full, gap) − τ_b(ŷ_base, gap)] donde ŷ se obtiene con nested group-K-fold CV (grupos = celdas HP) dentro de estrato; `full` = baselines ∪ features conjuntas multiescala; `base` = baselines ∪ features marginales (incluye todos los resúmenes derivables de las marginales). Agregación entre estratos por media ponderada por inversa de varianza.
- **E3 (transferencia):** mismo Δτ_b con predictor entrenado en todos los estratos menos uno (LOAO/LODO/LOOO/LOLO) y evaluado en el excluido, con pipeline congelada (tag `metric-freeze-v1`).
- **E4 (suficiencia):** k* = mínimo k tal que las top-k features (ranking fijado en DEV) alcanzan ≥95 % del Δτ_b del perfil completo.

### 3.3 Hipótesis operacionalizadas

- **H0:** E2 ≤ 0.02 (Δτ_b) con IC95 conteniendo 0 en todos los estratos, y E1 < 0.15 para todas las features conjuntas tras corrección BH.
- **H1 (información conjunta):** E2 > 0 con IC95 > 0 agregado; al menos una feature conjunta (SI o PD, ver 3.4) con E1 ≥ 0.15, q < 0.05.
- **H2 (multiescala):** Δτ_b(grid completo de σ vs mejor σ único elegido en folds internos) ≥ 0.02 con IC95 > 0.
- **H3 (condicionalidad):** interacciones significativas feature × {n_train, label_noise, arquitectura, loss} en el mixed model, con cambio de signo o magnitud ≥50 % entre regímenes.
- **H4 (compresión):** k* ≤ 3 en E4.
- **H5 (fragilidad):** drift mediano de features > 20 % bajo simetrías exactas, o E3 ≤ 0 en ≥ 2 protocolos de transferencia, o inversión de signo de E1 entre estratos.

Cualquiera de las seis es un resultado publicable; el manuscrito se redacta condicionado al patrón observado (§13).

### 3.4 Definiciones congeladas (FROZEN-xx; cambio ⇒ escalamiento nivel 3)

- **FROZEN-01 ΔL:** pérdida de datos del objetivo de entrenamiento (incluye label smoothing si el run lo usa; excluye término de weight decay), evaluada en modo eval sobre subconjunto fijo `train_eval` de 4096 ejemplos (seeded por run; todo el train si n_train < 4096), pérdidas por ejemplo en fp32, acumulación en fp64.
- **FROZEN-02 d_f canónica:** divergencia de Jensen–Shannon (base e) entre softmax(f_{θ*+δ}) y softmax(f_{θ*}) promediada sobre X_probe. Secundarias preregistradas: L2 entre logits centrados; coseno entre logits; Δmargen medio; tasa de disagreement top-1; KL simetrizada (reportar si estable). Ninguna otra distancia puede añadirse tras el piloto.
- **FROZEN-03 X_probe canónico:** 1024 inputs held-out de la distribución de entrenamiento, extraídos del pool de train ANTES de entrenar (nunca vistos por el optimizador), **etiquetas jamás usadas** en la construcción de la firma. Sensibilidad preregistrada: probe = inputs de train (1024); probe aumentado; probe desplazado (CIFAR-10-C severidad 1, solo Fase 3); probe destruido (píxeles permutados — control negativo).
- **FROZEN-04 familias de perturbación:** A isotrópica absoluta, σ_abs ∈ {1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1}; **B (canónica) relativa por capa**, δ_l = σ_rel · (‖θ_l‖₂/√d_l) · ε_l con ε_l ~ N(0, I), σ_rel ∈ {0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 0.5, 1.0}; C precondicionada diagonal-Fisher, δ ∝ (F̂_diag + λ)^{−1/2} ε reescalada a la norma esperada de B (λ = 1e-8 + mediana(F̂_diag)·1e-3), solo en submuestra del piloto (30 modelos) — su inclusión en el estudio principal se decide en el freeze; D controles de simetría (§4.6). Se perturban todos los parámetros entrenables incluidos los afines de BN; **las estadísticas running de BN no se perturban ni se recomputan** (modo eval; ablación BN-recompute solo tier 3). σ_rel = {0.5, 1.0} actúan como anclas de destrucción (control).
- **FROZEN-05 muestreo:** n_δ = 64 direcciones por familia con **common random numbers**: el mismo banco de 64 direcciones unitarias (seeded por run_id) se reescala a cada σ. Réplicas independientes (3 bancos) en submuestra de 30 modelos por estrato para ICC. Si el gate de fiabilidad falla, se duplica a 128 (decisión nivel 2, documentada).
- **FROZEN-06 features v1:** por (familia, σ): cuantiles {q10, q50, q90} de ΔL y de cada d_f; Spearman ρ_σ(ΔL, d_f); **SI(σ) = P[d_f ≤ τ_d | ΔL > ε_L]** (índice de sharpness espuria, ancla Functional-SAM); **PD(σ) = E[d_f | ΔL ≤ ε_L]** (diversidad funcional del plateau); masas de los 4 cuadrantes. CDF conjunta en rejilla congelada: σ ∈ {0.01, 0.03, 0.1} × ε_L ∈ {0.01, 0.05, 0.1, 0.5} nats × τ_d ∈ {0.005, 0.01, 0.05, 0.2} (JSD). Multiescala: pendiente d log q50(ΔL)/d log σ (ajuste en 2 regímenes), σ* (knee: primer σ con q50(ΔL) > 0.1), AUC de q50(d_f) sobre log σ. Opcional: Z(β, γ, σ) en rejilla 3×3 (β ∈ {1, 10, 100}, γ ∈ {0, 10, 100}) — se reporta solo si añade Δτ en DEV. Constantes provisionales de SI/PD: σ_mid = 0.03 (familia B), ε_L = 0.1 (SI) / 0.05 (PD), τ_d = 0.01 JSD; se fijan definitivamente en el freeze usando SOLO Fase 0 + DEV del piloto.
- **FROZEN-07 outcomes primarios:** accuracy gap y ECE (equal-mass, 15 bins; smECE secundario). Secundarios: NLL gap, test NLL, test accuracy, Brier. Extensión (solo tras validar MVP): CIFAR-10-C mean accuracy drop, estabilidad entre seeds.
- **FROZEN-08 unidad y clúster:** unidad experimental = run de entrenamiento (θ* final); clúster = celda de hiperparámetros; estrato = dataset × arquitectura. Checkpoints intermedios NO son observaciones.
- **FROZEN-09 separación de datos y DEV/LOCKBOX:** ver §4.7. El test oficial solo lo toca `src/evaluation/outcomes.py`.

### 3.5 Alcance y supuestos conservadores declarados

Dentro: clasificación de imágenes pequeña escala + 1 tabular; MLP/CNN/ResNet-18 (ViT-tiny solo tier 3); CE, CE+LS, Brier como pérdidas de entrenamiento; SGD-momentum y AdamW. Fuera: NLP/LLMs, Wang–Landau global, teoría nueva, métodos de entrenamiento nuevos, TDA. Supuestos: sin dropout en arquitecturas (elimina ambigüedad de modo eval); épocas fijas sin early stopping (elimina un canal de leakage); aumento de datos solo como factor del grid en CIFAR-10; etiquetas con ruido inyectado simétrico seeded; gap medido contra etiquetas limpias del train propio.

---

## 4. Experimental design

### 4.1 Fase 0 — validación matemática y de software (sin GPU relevante)

1. **Cuadrático analítico:** L(θ) = ½(θ−θ*)ᵀH(θ−θ*) con H diagonal conocida (d = 10³). Formas cerradas: E[ΔL] = ½σ²tr(H), Var[ΔL] = ½σ⁴tr(H²); para mapa lineal + softmax, d_f computable semi-analíticamente por MC denso. Test: error relativo del estimador < 1e-3 con n_δ = 4096; escalado del error ∝ n_δ^{−1/2}.
2. **Regresión logística** (convexa, MNIST 2 clases): perfiles suaves, monótonos en σ; sin estructura multiescala espuria.
3. **Red lineal profunda** (3 capas): simetrías continuas exactas (reescalado compensado) → verificar que d_f = 0 y que ΔL cambia — separación demostrada de los dos canales.
4. **Función sintética 2D** multiescala (suma de cuencas anidadas): el perfil recupera las escalas por construcción.
5. **Tests de invariancia:** permutación de neuronas y reescalado ReLU compensado preservan logits (|Δ| < 1e-5) y por tanto d_f = 0 exacto en familia D.
6. **Precisión numérica:** a σ mínima, ΔL ~ 1e-6; validar acumulación fp64 (test de cancelación catastrófica).

### 4.2 Fase 1 — piloto (mata-hipótesis rápido)

- **Dataset:** Fashion-MNIST. **Arquitecturas:** MLP 2×512 (~700k params) y SmallCNN (~0.5M, 4 conv + GAP, sin BN para admitir simetría ReLU exacta; variante con BN como sensibilidad).
- **Grid:** optimizador {SGD m=0.9, AdamW} × lr {bajo, alto} × wd {0, 5e-4} × batch {64, 256} × label smoothing {0, 0.1} × label noise {0, 0.2} × n_train {5k, 50k} × arch {MLP, CNN}. Muestreo LHS seeded de **64 celdas × 3 seeds = 192 runs**, 40 épocas fijas, cosine.
- **Subpoblación matched-loss:** 16 runs adicionales entrenados hasta train CE ≤ 0.05 (cap 120 épocas) para pares con igual train loss y distinto gap.
- **Mediciones:** perfiles familias A y B completos (+C en 30 modelos), 6 distancias, réplicas ×3 en 30 modelos, batería completa de baselines, controles negativos.
- **Preguntas → gates:** fiabilidad (G1), señal por escala (G2), conjunta vs marginales (G3), supervivencia a controles B1 (G4), reparametrización (G5), costo (G6). Números en §12.

### 4.3 Fase 2 — estudio principal (gated por GNG-1)

- **FMNIST extendido:** +96 runs (celdas nuevas del mismo grid, incluye Brier loss como tercer objetivo).
- **CIFAR-10:** ResNet-18-CIFAR (~11M): 48 celdas LHS × 3 seeds = 144 runs (80 épocas, bs 128, AMP en training; grid: lr, wd {0, 1e-4, 5e-4}, LS {0, 0.1}, noise {0, 0.1, 0.2}, n_train {10k, 50k}, aug {none, basic}, opt {SGD, AdamW}); SmallCNN: 32 celdas × 3 = 96 runs.
- **Tabular (control):** Covertype (UCI, 7 clases, subsamples 20k/100k), MLP: 32 celdas × 3 = 96 runs.
- Total principal: **432 runs** (+192 del piloto como DEV adicional). Justificación de N: §5.6.
- **Partición DEV/LOCKBOX:** las celdas del estudio principal se parten 50/50 (estratificado por dataset×arch, seeded). El piloto entero es DEV. Toda decisión de diseño usa solo DEV; los endpoints primarios se evalúan una única vez en LOCKBOX tras el freeze.

### 4.4 Fase 3 — transferencia (pipeline congelada)

Protocolos: leave-one-architecture-out (MLP/CNN/ResNet), leave-one-dataset-out (FMNIST/CIFAR-10/Covertype), leave-one-optimizer-out, leave-one-loss-out. El predictor y toda la pipeline de features quedan fijados por `metric-freeze-v1`; ninguna selección posterior. Extensión (opcional, tier ≥ 2 con presupuesto restante): outcomes de robustez CIFAR-10-C; ViT-tiny y CIFAR-100 solo tier 3.

### 4.5 Geometrías de perturbación

Ver FROZEN-04. Expectativas preregistradas (no supuestos): familia A no comparable entre modelos de distinta escala de pesos (se espera que falle el ataque de simetrías); familia B parcialmente robusta a reescalado; familia C potencialmente superior pero más cara y dependiente del estimador de Fisher.

### 4.6 Controles de simetría (familia D)

(1) Permutación aleatoria de neuronas/canales (todas las arquitecturas); (2) reescalado compensado ReLU (α, 1/α) con α ∈ {0.5, 2, 10} en MLP/CNN sin BN; (3) reescalado consistente con BN en ResNet (escala del conv absorbida en γ/β y running stats — exacto en modo eval). Procedimiento: aplicar transformación → re-perfilar (24 modelos por estrato) → tabla de drift relativo por feature y familia. **No se declara invariancia sin este experimento.**

### 4.7 Separación de datos y prevención de leakage

Por dataset: `train_pool` → {`train_fit` (pesos), `probe_pool` (2048, etiquetas selladas; 1024 canónicas), `val_sanity` (2048, solo curvas de sanidad, no selección)}; `test oficial` → solo outcomes. A nivel de población de modelos: DEV/LOCKBOX (§4.3). El test final es inaccesible durante la elección de σ, ε, τ, distancia, perturbación, features y predictores: garantizado por (a) partición DEV/LOCKBOX, (b) guard técnico — solo `src/evaluation/outcomes.py` puede construir el loader de test (test de import por AST lo verifica), (c) outcomes de LOCKBOX escritos en `artifacts/lockbox/` y leídos únicamente por `scripts/final_eval.py` tras el tag de freeze.

### 4.8 Baselines obligatorios (clasificados)

**Científicos** (competidores): margen (mediana del margen de logits normalizado), L2-path-norm (truco de pesos al cuadrado), λ_max(H) (Lanczos 20 iter, HVP sobre 2048 ej.), tr(H) (Hutchinson 16 sondas), sharpness de peor caso (3 pasos de ascenso, ρ ∈ {0.01, 0.05}, versión absoluta y adaptativa), expected sharpness E[ΔL] a σ_mid, PAC-Bayes-σ (bisección hasta E[ΔL] = 0.1), local entropy proxy −(1/β)·log E[e^{−βΔL}] (β ∈ {1, 10}; reutiliza las muestras del perfil), volumen local proxy log P[ΔL ≤ 0.1], **estabilidad funcional escalar E[JSD] a σ_mid (reproducción FSFP-like — baseline crítico)**, functional-KL escalar. **Variables de control:** train loss/acc/NLL, ‖θ‖₂, #params, n_train, label_noise. **Confounders potenciales** (siempre en B0): optimizador, lr, wd, batch, LS, aug, arquitectura, dataset. Nota de diseño: local entropy, volumen, expected sharpness y PAC-Bayes-σ se **derivan de nuestras propias marginales** — la ablación "conjunta vs marginales" queda así perfectamente controlada.

### 4.9 Outcomes

MVP: accuracy gap, ECE-15-equal-mass (primarios); NLL gap, test NLL, test acc, Brier, smECE (secundarios). Extensión: CIFAR-10-C, estabilidad entre seeds. Adversarial/OOD amplio: fuera de alcance (declarado).

### 4.10 Controles negativos y mapa de falsificación

| Control | Falsifica / detecta |
|---|---|
| Shuffle firma↔modelo dentro de celda | Cualquier señal residual = bug/leakage (esperado Δτ ≈ 0) |
| Probe aleatorio (ruido) y destruido | Dependencia de d_f del contenido del probe (H5 si la señal no cae) |
| Etiquetas 100 % aleatorias (celdas dedicadas) | El perfil debe distinguir memorización (si no, H1 débil) |
| Predictor solo-hiperparámetros (B0) | Si B0 ≈ full ⇒ la geometría es redundante (H0) |
| Solo train loss + margen (B1) | Señal barata suficiente ⇒ H0/H4 |
| σ extremos solos | Si todo el Δτ vive en σ ∈ {0.5, 1} ⇒ artefacto de destrucción |
| Modelos no convergidos (10 % épocas) | El perfil no debe "predecir" allí lo que no existe |
| Pares matched-loss | Si el perfil no separa gaps a igual train loss ⇒ sin info incremental real |
| Reparametrización exacta (D) | Drift > umbral ⇒ H5 (fragilidad paramétrica) |

---

## 5. Statistical analysis plan (preregistrado; cambios ⇒ nivel 3)

### 5.1 Estructura

Unidad = run; clúster = celda HP; estrato = dataset × arquitectura. Features y outcomes estandarizados por estrato (rank-based para Spearman/Kendall; z-score para regresión). Todo IC por **bootstrap por clúster** (remuestreo de celdas, B = 2000). Tests de permutación (B = 1000) permutan firmas entre runs **dentro de estrato**.

### 5.2 Endpoints primarios (α = 0.05, bilaterales; solo 3)

- **P1 (H1):** Δτ_b (E2) de {baselines ∪ marginales} → {∪ conjuntas multiescala}, agregado sobre estratos de LOCKBOX. Éxito: Δτ_b ≥ 0.03 e IC95 > 0.
- **P2 (H1, features nombradas):** ρ_parcial (E1) de SI(σ_mid) y PD(σ_mid) sobre {gap, ECE}; BH sobre las 4 combinaciones. Éxito: |ρ| ≥ 0.15 con q < 0.05 en ≥ 2 estratos sin inversión de signo entre estratos.
- **P3 (H2):** Δτ_b(σ-grid completo vs mejor σ único elegido en folds internos) ≥ 0.02, IC95 > 0.

Secundarios y exploratorios: resto de E1 por feature (BH por familia), H3 vía interacciones, E4 (curva de suficiencia), transferencia E3, robustez. Todos se reportan, ninguno se promociona a primario post hoc.

### 5.3 Maquinaria predictiva

Nested group-K-fold (K = 10 exterior, 5 interior; grupos = celdas): ridge (primario, interpretable) y GBM pequeño (depth ≤ 3, sensibilidad). Conjuntos de features: B0 (hiperparámetros), B1 (+ train loss/margen/normas), B2 (+ geometría escalar: Hessiano, sharpness, PAC-Bayes-σ, local entropy, volumen), B3 (+ estabilidad funcional escalar), M (+ todas las marginales multiescala), J (+ conjuntas multiescala). La cadena B0→…→J da la curva de información incremental completa.

### 5.4 Modelos inferenciales

MixedLM: `gap_std ~ SI_mid + PD_mid + trainloss + margin + logL2 + covariables + (1|celda)`, efectos fijos por estrato; errores robustos por clúster; VIF < 10; β estandarizados. Interacciones para H3: feature × n_train, × label_noise, × arch, × loss.

### 5.5 Incertidumbre Monte Carlo y atenuación

ICC(2,1) por feature con 3 réplicas × 30 modelos/estrato; SE por bootstrap sobre las 64 δ; corrección de atenuación de Spearman reportada (ρ_true ≤ ρ_obs/√(rel)); análisis SIMEX de sensibilidad para P2. Gate: fiabilidad mediana ≥ 0.9 (si < 0.9, n_δ → 128; si sigue < 0.7, la feature se excluye ANTES de mirar outcomes).

### 5.6 Potencia y tamaño muestral

Analítico (Fisher-z): detectar ρ_parcial = 0.2 con α = 0.05, poder 0.8 ⇒ n ≈ 194 runs/estrato agregando estratos afines; el piloto (192) queda en el límite ⇒ MDE declarado del piloto: ρ ≥ 0.2, Δτ ≥ 0.05. Para Δτ no hay forma cerrada ⇒ **T15: simulación preregistrada** (meta-datasets sintéticos con fiabilidad plug-in del piloto, estructura de clúster real, efectos {0, 0.02, 0.05, 0.1}) ejecutada ANTES de analizar el piloto; fija el N final del estudio principal (por defecto 432 + 192, LOCKBOX ≈ 216 ⇒ MDE ≈ Δτ 0.05 por estrato, ≈ 0.03 agregado).

### 5.7 Reglas de reporte

Se reportan todos los endpoints preregistrados con IC, todos los controles negativos, la curva completa B0→J, y las desviaciones (docs/deviations.md) en el apéndice del paper. Ningún resultado se omite por signo. Correlación agregada dentro de un único dataset nunca se presenta como evidencia principal.

---

## 6. Compute plan

Perfil por modelo (familias A+B): 2 × 8σ × 64δ = 1024 evaluaciones fused sobre 5120 inputs (4096 train_eval + 1024 probe) ≈ 3.3×10⁹ sample-forwards en tier 2 — ~10-30 % del costo de entrenamiento por modelo (gate G6 lo verifica).

| | **Tier 1: mínimo** (T4/Colab/MPS) | **Tier 2: GPU consumo** (RTX 3090/4090) — REFERENCIA | **Tier 3: académico moderado** (4×A100 ~1 sem) |
|---|---|---|---|
| Runs de entrenamiento | Fase 0 + piloto reducido: 96 (solo FMNIST-MLP/CNN) | 192 piloto + 432 principal + 16 matched = 640 | +seeds (×1.5), +ViT-tiny 144, +CIFAR-100 96 ⇒ ~1100 |
| Perturbaciones evaluadas | 96 × 384 (B, 6σ, 64δ) ≈ 37k | 640 × 1024 ≈ 655k | ~1.7M (+familia C completa) |
| GPU-h entrenamiento | ~8 | ~75 | ~350 |
| GPU-h perfiles | ~5 | ~60 | ~200 |
| GPU-h baselines+controles+réplicas | ~5 | ~35 | ~120 |
| **GPU-h total (±25 %)** | **~20** | **~170–200** | **~600–800** |
| Almacenamiento | < 5 GB | ~25–40 GB (checkpoints 10 GB, parquet < 1 GB, datasets, réplicas) | ~80–120 GB |
| Duración (wall) | 3–4 días | ~8–10 semanas totales del proyecto (cómputo ~2 semanas) | ~6 semanas totales |
| Conclusiones posibles | Fiabilidad + H1 preliminar 1 dataset; sin transferencia ni claims fuertes | Endpoints P1–P3, transferencia 3×3, auditoría completa — **preprint completo** | + H3 regímenes, ViT, robustez C10-C, ablación BN |

**Cronograma tier 2:** S1: M0 + Fase 0 · S2–S3: piloto + GNG-1 · S4–S6: estudio principal · S7: freeze + LOCKBOX + transferencia · S8–S9: análisis final, figuras, manuscrito · S10: auditorías, paquete arXiv, release.

**Ahorro:** CRN entre escalas; evaluación fused; AMP solo en training (perfiles en fp32/64); baselines de entropía/volumen reutilizan muestras del perfil; resume por registry; checkpoints solo finales (fp32); familia C solo en submuestra piloto. **Presupuesto máximo de ejecución sin escalar: tier activo + 20 %.**

---

## 7. Implementation architecture

### 7.1 Decisiones de tooling (congeladas salvo nivel 2 justificado)

Python ≥ 3.11, PyTorch ≥ 2.4 (+torchvision), **pydantic v2 + YAML** para configs (sin Hydra: la matriz de experimentos es plana y el registry propio da trazabilidad; sin Lightning: loops simples y control total del determinismo; sin Accelerate: mono-GPU), uv para lock, pytest, ruff + mypy, pandas + pyarrow (Parquet), matplotlib, scipy + scikit-learn + statsmodels, tqdm. Logging JSONL estructurado por run. Sin servicios externos (no W&B).

### 7.2 Estructura del repositorio (este directorio, `ml_rs/`, es el repo; se inicializa con `git init`)

```
ml_rs/
├── RESEARCH_PLAN.md              # este documento (canónico)
├── execution_manifest.yaml
├── configs/{datasets,models,training,probes,experiments}/
├── src/
│   ├── data/        # splits canónicos, label noise, probe loaders (labels=None), guards
│   ├── models/      # mlp.py, cnn_small.py, resnet_cifar.py, registry
│   ├── training/    # train.py (épocas fijas), matched_loss.py, checkpoints
│   ├── perturbations/  # families.py (A/B/C), direction_bank.py (CRN), symmetry.py (D)
│   ├── functional_metrics/  # distances.py (6), fused_eval.py (ΔL+d_f, fp64 acc)
│   ├── loss_profiles/       # profile_builder.py, features_v1.py, reliability.py
│   ├── baselines/   # hessian.py (HVP/Lanczos/Hutchinson), sharpness.py, norms.py, scalar_stability.py
│   ├── evaluation/  # outcomes.py (ÚNICO módulo con acceso a test), lockbox.py
│   ├── statistics/  # partial_corr.py, nested_cv.py, mixed_models.py, bootstrap.py, permutation.py, power_sim.py
│   └── utils/       # seeds.py, registry.py, config.py, jsonl_log.py
├── scripts/         # train_grid.py, build_profiles.py, compute_baselines.py, analyze.py, final_eval.py, novelty_audit.py, make_figures.py, make_tables.py, build_arxiv.py
├── tests/           # unit + integration + leakage_guard (AST) + symmetry properties
├── experiments/     # definiciones de grids (pilot.yaml, main_*.yaml, controls.yaml)
├── artifacts/{checkpoints,profiles,metrics,tables,figures,lockbox,registry}/
├── docs/{decision_log.md,deviations.md,escalations/,templates/,prereg_v1.md,claims_matrix.md,arxiv_checklist.md,REPRODUCING.md}
├── paper/           # main.tex, sections/, figures→symlink artifacts/figures, bib
├── environment/     # uv.lock, pyproject.toml, capture de entorno por run
├── Makefile         # setup test lint smoke phase0 pilot gate main freeze transfer figures paper arxiv
└── README.md
```

### 7.3 Interfaces públicas clave (firmas congeladas a nivel semántico)

```python
# src/perturbations/families.py
class PerturbationFamily(Protocol):
    name: str
    def sample(self, model: nn.Module, sigma: float, direction_idx: int, bank: DirectionBank) -> PerturbationVector: ...
@contextmanager
def applied(model: nn.Module, delta: PerturbationVector): ...  # aplica in-place y restaura SIEMPRE

# src/functional_metrics/fused_eval.py
def evaluate_perturbation(model, delta, train_eval: FixedBatch, probe: FixedBatch,
                          base_outputs: BaseOutputs, loss_spec: LossSpec) -> PerturbationRow
# PerturbationRow: (run_id, family, sigma, delta_idx, delta_loss: float64, jsd, l2_logits, cos, dmargin, disagree, kl_sym)

# src/loss_profiles/profile_builder.py
def build_profile(run_id: str, cfg: ProfileConfig) -> Path  # parquet largo, resume-safe, replicate_id

# src/loss_profiles/features_v1.py
def extract_features(profile_parquet: Path, spec: FeatureSpecV1) -> dict[str, float]  # FEATURES_V1.yaml congelado

# src/statistics/nested_cv.py
def incremental_delta_tau(meta: DataFrame, base_cols, add_cols, group_col="cell_id",
                          outcome="gap_acc", model="ridge") -> DeltaTauResult  # con bootstrap por clúster
```

Formatos Parquet congelados: `registry/runs.parquet` (run_id = sha256(config_canónica + seed + code_sha)[:16], estado, celda, estrato, rutas), `profiles/raw_*.parquet` (filas PerturbationRow), `metrics/{baselines,features,outcomes}.parquet`, `metrics/meta.parquet` (join validado). Toda fila lleva run_id + config_hash + code_sha.

### 7.4 Contrato de ejecución y autoridad de decisión (obligatorio, del anexo de gobernanza)

- **Control científico (congelado, cambio solo por escalamiento):** pregunta, hipótesis, estimandos E1–E4, outcomes primarios, FROZEN-01…09, separación de datos y DEV/LOCKBOX, baselines obligatorios, plan estadístico §5, gates §12, claims centrales, alcance final, presupuesto por tier.
- **Ejecución delegada (sin aprobación previa, niveles 1–2):** implementación, debugging, rendimiento, batching/AMP-en-training, retries, refactors internos, dependencias equivalentes, logging, gestión de artefactos, ajustes metodológicos de bajo riesgo validados (p. ej. n_δ 64→128, tamaño de batch de evaluación, tolerancias numéricas), reducciones temporales para depurar.
- **Escalamiento (nivel 3) obligatorio ante:** cambio de pregunta/hipótesis/estimando/outcome primario; cualquier uso de test para diseñar; eliminar un baseline obligatorio; modificar gates; presupuesto > +20 % del tier; abandono de fase; dataset/arquitectura/pérdida nueva como evidencia central; cambio del plan estadístico principal; novedad invalidada por paper nuevo; error que invalida resultados ya usados; cambio de claims centrales; decisión irreversible de alto impacto; cambio de la definición de done.
- **Clasificación de situaciones inesperadas:** Nivel 1 (operativa): analizar→decidir→implementar→testear→documentar→continuar. Nivel 2 (metodológica menor): alternativas→opción más conservadora→prueba de validación→comparación con la implementación original cuando sea posible→documentar→continuar solo si se mantienen los criterios de aceptación. Nivel 3 (crítica): aislar→suspender solo tickets dependientes→preparar alternativas→informe ESC-XXX→continuar con trabajo independiente→esperar la decisión de control científico antes de producir resultados dependientes.
- **Registros obligatorios:** `docs/decision_log.md` (entradas DEC-XXX con el template del anexo: fecha, fase, ticket, nivel, alternativas, decisión, justificación, validación, impactos, reversibilidad, archivos, escalamiento sí/no), `docs/deviations.md` (toda diferencia spec↔ejecución, aunque sea legítima; sin desviaciones silenciosas), `docs/escalations/ESC-XXX.md` (template del anexo con opciones A/B, recomendación, tickets bloqueados y trabajo que continúa). Los tres templates se instalan en `docs/templates/` en T00.
- **Regla de no bloqueo:** un escalamiento nunca detiene tickets independientes; se conservan artefactos y no se repite cómputo.

---

## 8. Ordered execution backlog

**Convenciones de defaults** (aplican a todo ticket salvo indicación): *Permitido:* decisiones nivel 1–2 con entrada DEC-XXX. *Congelado:* todo FROZEN-xx referenciado y las interfaces §7.3. *Escalamiento:* condiciones §7.4. *Aceptación mínima:* `make test` verde (unit + leakage guard), lint limpio, artefactos declarados presentes y registrados, entrada en decision_log si hubo decisiones. *Presupuesto:* CPU salvo indicación. Cada ticket desbloquea el siguiente salvo grafo explícito.

**FASE P0 — infraestructura y validación**

- **T00 Scaffold.** Objetivo: repo ejecutable vacío. Crear: pyproject + uv.lock, Makefile, pre-commit (ruff/mypy/pytest), árbol §7.2, docs/templates/{decision,deviation,escalation}.md, decision_log.md y deviations.md inicializados, README. Tests: `make test` corre suite vacía; `make lint`. Acepta: CI local verde. Desbloquea T01.
- **T01 Config, seeds y registry.** Crear: `utils/config.py` (pydantic v2, carga YAML con includes, serialización canónica), `utils/seeds.py` (seed global → seeds derivadas por sha256(run_id, propósito)), `utils/registry.py` (runs.parquet, estados {pending,running,done,failed}, resume idempotente). Tests: misma config ⇒ mismo run_id; seeds reproducibles; doble registro no duplica (test §17.12). Acepta: round-trip config→hash estable. Desbloquea T02, T03.
- **T02 Datos y splits.** Crear: `data/` con FMNIST, CIFAR-10, Covertype (descarga con sha256 registrado), protocolo de splits FROZEN-09 (train_fit/probe_pool/val_sanity + test), inyección de label noise seeded (guardando máscara), probe loaders con `labels=None` estructural, particiones con hash en registry. Tests: splits disjuntos; hash estable; probe sin etiquetas accesibles; test solo importable desde evaluation (guard AST §17.10). Acepta: `scripts/print_splits.py` reproduce hashes documentados.
- **T03 Modelos.** Crear: MLP-512×2, SmallCNN (sin BN; variante `cnn_small_bn`), ResNet-18-CIFAR; sin dropout; init seeded; API `param_vector()/load_vector()`, máscaras por capa, conteo de params. Tests: shapes, determinismo de init, forward reproducible. Desbloquea T04, T06.
- **T04 Entrenamiento.** Crear: `training/train.py` (épocas fijas, SGD-m/AdamW, cosine, LS, Brier opcional, AMP opcional en training, JSONL log, checkpoint final fp32 + metrics.json), `matched_loss.py` (parada por umbral de train CE, cap de épocas). Tests: run de 2 épocas reproducible bit-a-bit con misma seed (CPU); resume desde checkpoint. Acepta: 1 run FMNIST-MLP 5 épocas alcanza acc > 0.85. Presupuesto: < 0.5 GPU-h.
- **T05 Outcomes.** Crear: `evaluation/outcomes.py` (test acc/NLL/ECE-15-equal-mass/smECE/Brier; gap contra etiquetas limpias; métricas train limpias y ruidosas), `evaluation/lockbox.py` (enruta outcomes de celdas LOCKBOX a `artifacts/lockbox/`). Tests: ECE de un clasificador perfectamente calibrado sintético ≈ 0; guard de import; lockbox no legible por statistics/ (test AST). Desbloquea T13.
- **T06 Motor de perturbaciones.** Crear: `perturbations/families.py` (A, B, C según FROZEN-04), `direction_bank.py` (64 direcciones CRN seeded por run, reescalado por σ), context manager `applied` con restauración garantizada (try/finally) y verificación de norma. Excluye buffers BN; incluye afines. Tests: §17.1 (δ=0 ⇒ ΔL=0, d_f=0), §17.2 (misma seed ⇒ misma perturbación), §17.3 (normas por capa correctas para familia B, error < 1e-6), restauración exacta tras excepción. Desbloquea T07.
- **T07 Evaluador fused.** Crear: `functional_metrics/distances.py` (6 distancias FROZEN-02, fp32), `fused_eval.py` (una pasada por train_eval+probe concatenados; pérdidas por ejemplo fp32, acumulación fp64; base_outputs cacheados). Tests: §17.6 (outputs idénticos ⇒ todas las distancias = 0), JSD ∈ [0, ln2], simetría de JSD, cancelación numérica (modelo cuadrático a σ=1e-4 con error < 1e-3). Desbloquea T08.
- **T08 Constructor de perfiles.** Crear: `loss_profiles/profile_builder.py` (grid FROZEN-04/05, parquet largo, resume por (run, familia, σ, δ) faltantes, replicate_id, SE bootstrap por perfil), CLI `scripts/build_profiles.py`. Tests: §17.8 (CDF monótonas en ε y τ), §17.9 (probabilidades ∈ [0,1]), resume sin duplicar (§17.12), conteo exacto de filas. Acepta: perfil completo de 1 modelo FMNIST en < 3 min GPU. Desbloquea T10, T12.
- **T09 Simetrías (familia D).** Crear: `perturbations/symmetry.py` (permutación de neuronas/canales; reescalado ReLU compensado; reescalado BN-consistente para ResNet). Tests: §17.4 y §17.5 (|Δlogits| < 1e-5 en fp32 para las tres transformaciones y las tres arquitecturas aplicables). Desbloquea T17.
- **T10 Suite Fase 0.** Crear: `tests/phase0/` + `scripts/run_phase0.py`: cuadrático analítico (formas cerradas §4.1), logística, red lineal profunda, sintético 2D, curvas de convergencia n_δ ∈ {8…512} (§17.7); genera `artifacts/metrics/phase0_report.md` con PASS/FAIL por criterio. Acepta: **GNG-0** — error relativo < 1e-3 (cuadrático, n_δ=4096); pendiente MC ≈ −1/2 (±0.1 en log-log); simetrías exactas verdes. STOP si falla tras 2 iteraciones de corrección → ESC.

**FASE P1 — piloto**

- **T11 Baselines.** Crear: `baselines/` completo (§4.8; HVP con doble backward verificado contra Hessiano analítico pequeño — test dedicado §15-riesgo; Lanczos validado contra eigh en red de juguete). Tests: λ_max de cuadrático conocido exacto; path-norm de red lineal = producto de normas. Presupuesto: ~2-4 min/modelo GPU. Depende de T04. Desbloquea T13.
- **T12 Features v1.** Crear: `loss_profiles/features_v1.py` + `configs/FEATURES_V1.yaml` (FROZEN-06 con constantes provisionales), versionado semántico del diccionario. Tests: features de perfil sintético con valores conocidos; monotonía de CDF features; NaN-safety (σ de destrucción). Desbloquea T13.
- **T13 Ensamblado de meta-dataset.** Crear: `scripts/assemble_meta.py` (join registry × outcomes × baselines × features; checks de integridad: 1 fila/run, sin NaN inesperados, exclusión de LOCKBOX marcada). Tests: leakage guard integral (meta de DEV no contiene filas LOCKBOX). Desbloquea T14.
- **T14 Motor estadístico.** Crear: `statistics/` completo (§5: ρ_parcial Spearman con bootstrap por clúster, nested group-CV Δτ con cadena B0→J, permutación, MixedLM, BH, ICC/fiabilidad, SIMEX). Tests: recupera efectos en datos sintéticos con estructura de clúster conocida; Δτ ≈ 0 bajo permutación; cobertura nominal del bootstrap en simulación pequeña. Desbloquea T15.
- **T15 Simulación de potencia (preregistrada).** Crear: `statistics/power_sim.py` + `artifacts/metrics/power_report.md`: MDE del piloto y N del estudio principal bajo fiabilidad plug-in. **Debe completarse y commitearse ANTES de ejecutar T18 (análisis del piloto).** Acepta: informe con curvas poder-vs-N para Δτ ∈ {0.02, 0.05, 0.1}.
- **T16 Lanzamiento del piloto.** Crear: `experiments/pilot.yaml` (grid §4.2, LHS seeded), `scripts/train_grid.py` (cola secuencial con resume, contabilidad de GPU-h en registry). Ejecutar: 192 runs + 16 matched-loss + perfiles (A, B; C en 30) + réplicas ICC (30×3) + baselines. Acepta: ≥ 98 % runs `done`; presupuesto ≤ 30 GPU-h (tier 2); registro de consumo real. Presupuesto: ~25-30 GPU-h.
- **T17 Controles negativos.** Ejecutar sobre el piloto: shuffle, probe aleatorio/destruido, celdas de etiquetas aleatorias (8 celdas dedicadas), ataque de simetrías (24 modelos, tabla de drift por feature×familia), no-convergidos (checkpoints al 10 % de épocas de 16 runs), predictor B0. Salida: `artifacts/metrics/controls_report.md`. Depende de T09, T14, T16.
- **T18 Análisis del piloto + informe GNG-1.** Ejecutar `scripts/analyze.py --phase pilot` (solo DEV; el piloto es todo DEV): fiabilidad, señal por escala, cadena B0→J, P2 provisional, controles. Salida: `artifacts/metrics/gng1_report.md` con cada gate G1–G6 evaluado numéricamente y recomendación. **La decisión GO/NO-GO/PIVOT queda reservada al control científico** (stop condition del manifiesto). Ningún resultado de test de LOCKBOX existe aún.

**FASE P2 — estudio principal (bloqueada por GNG-1 = GO)**

- **T19 Configs del estudio principal.** Crear: `experiments/main_{fmnist,cifar10,covertype}.yaml` (§4.3), partición DEV/LOCKBOX seeded y commiteada ANTES de entrenar, celdas Brier. Acepta: partición auditada (test: estratificación correcta, proporción 50±5 %).
- **T20 Ejecución principal.** Ejecutar: 432 runs + perfiles + baselines + réplicas (30/estrato). Acepta: ≥ 97 % done; consumo ≤ presupuesto tier + 20 % (si no: ESC por presupuesto). Presupuesto: ~140-170 GPU-h.

**FASE P3 — freeze y evaluación confirmatoria**

- **T21 Freeze de métricas + re-auditoría de novedad.** Fijar constantes FEATURES_V1 definitivas usando SOLO DEV; commitear `docs/prereg_v1.md` (endpoints, umbrales, N, exclusiones); ejecutar `scripts/novelty_audit.py` (consultas congeladas; hits → ESC-novelty); tag `metric-freeze-v1`. **Aprobación explícita del control científico = GNG-2.** Congela: todo el diccionario de features y el plan §5.
- **T22 Evaluación LOCKBOX + transferencia.** Ejecutar `scripts/final_eval.py` (una sola vez; endpoints P1–P3 en LOCKBOX; E3 en los 4 protocolos leave-one-out; controles negativos confirmatorios). Salida: `artifacts/metrics/final_results.parquet` + informe. Regla: cero iteración post hoc; cualquier análisis adicional se etiqueta exploratorio.
- **T23 Extensión de robustez (opcional; solo si presupuesto restante > 15 % del tier).** CIFAR-10-C outcomes + endpoints secundarios. No bloquea el paper.

**FASE P4 — síntesis y preprint (el paper es obligatorio en toda rama)**

- **T24 Figuras y tablas.** Crear: `scripts/make_figures.py`, `make_tables.py` — F1–F8 y T1–T5 (§13) regeneradas 100 % desde Parquet (test §17.11: borrar figures/ y regenerar byte-estable módulo metadatos). Estilo: matplotlib, paleta accesible, una fuente.
- **T25 Manuscrito.** Crear: `paper/main.tex` (formato TMLR como base, opción arXiv standalone), sections/ (§13), bib verificada (todas las entradas §2 con IDs correctos), tablas via \input desde artifacts/tables, `docs/claims_matrix.md` (claim ↔ evidencia ↔ figura/tabla ↔ endpoint). Acepta: compila sin warnings críticos; cero números hardcodeados (script de verificación greppea dígitos en tex fuera de \input).
- **T26 Sensibilidad y limitaciones.** Análisis preregistrados de sensibilidad (probe set ×4, distancia ×6, n_δ, BN-variante, familia A vs B) + sección de limitaciones redactada (incluye: no causalidad, escala pequeña, cobertura de arquitecturas, fragilidad residual).
- **T27 Auditoría de claims.** Revisión sistemática: cada afirmación del manuscrito enlazada en claims_matrix con evidencia y fuerza permitida según §13.5; endpoints reportados exactamente como prereg_v1 (desviaciones citadas); afirmaciones prohibidas (§2.5) ausentes (checklist). Se produce un informe; **aprobación del control científico = GNG-3.**
- **T28 Auditoría de reproducibilidad.** Re-ejecución limpia (entorno nuevo desde uv.lock): 2 runs de entrenamiento + sus perfiles + regeneración de todas las figuras/tablas; tolerancias documentadas. Salida: `docs/REPRODUCING.md` con tiempos y comandos exactos.
- **T29 Paquete arXiv.** Crear: `scripts/build_arxiv.py` (fuente aplanada, .bbl, figuras finales, metadatos: título, abstract, autores placeholder, **cs.LG primaria; stat.ML secundaria**, licencia CC-BY-4.0), `docs/arxiv_checklist.md` completado (compilación en TeXLive limpio, tamaño < 50 MB, sin rutas absolutas, anonimato no requerido para arXiv). Acepta: tarball compila en contenedor limpio.
- **T30 Release + recomendación de venue.** Tags `v1.0-paper` (código) y release de resultados (bundle de artifacts con sha256 + manifest de linaje); memo `docs/venue_memo.md`: recomendación según resultado (§13.6). **Cierre del proyecto = definición de done.**

---

## 9. Execution manifest

Archivo canónico: `execution_manifest.yaml` (raíz del repo). Contenido íntegro en ese archivo; resumen de fases: P0 (T00–T10, gate GNG-0) → P1 (T11–T18, gate GNG-1, decisión de control científico) → P2 (T19–T20) → P3 (T21–T23, gates GNG-2) → P4 (T24–T30, gate GNG-3, done). Incluye `decision_authority`, `escalation_required_for`, niveles de delegación, tiers de presupuesto, comandos, acceptance checks y stop conditions por fase.

---

## 10. Reproducibility plan

- **Entorno:** uv.lock commiteado; python y torch pinneados (variante CUDA documentada); captura por run de pip freeze + driver + GPU + plataforma en el JSONL.
- **Determinismo:** `torch.use_deterministic_algorithms(True)` donde viable, cudnn.deterministic, TF32 off en evaluación de perfiles; no determinismo bit a bit entre GPUs distintas — se declara y las tolerancias se documentan en REPRODUCING.md.
- **Seeds:** seed maestra del proyecto = 20260716; toda seed derivada = sha256(maestra, run_id, propósito); registradas en registry.
- **Procedencia de datos:** descargas con sha256 verificado; máscaras de label noise y particiones guardadas como artefactos con hash.
- **Linaje de artefactos:** toda fila Parquet lleva (run_id, config_hash, code_sha, replicate_id); figuras/tablas declaran sus Parquet de origen en metadatos; `make figures` regenera todo desde crudos (test §17.11).
- **DEV/LOCKBOX:** partición commiteada antes de entrenar; outcomes LOCKBOX en directorio guardado; tag `metric-freeze-v1` separa diseño de confirmación; git history es el registro de prerregistro.
- **Releases:** v1.0-paper + bundle de resultados con checksums (T30).

---

## 11. Risk register

| Riesgo | P | I | Señal de detección | Mitigación | Condición de abandono/reformulación |
|---|---|---|---|---|---|
| Campo se mueve y publica lo esencial | media | alto | novelty_audit.py hit; alertas T21 | re-auditoría en gates; pivot a réplica+extensión | hit exacto ⇒ ESC: reposicionar como estudio confirmatorio/auditoría |
| Novedad insuficiente para reviewers | media | medio | feedback en GNG-3 | framing de metrología+prereg; TMLR como venue | nunca aborta el preprint |
| Sin señal incremental (H0) | media-alta | bajo (por diseño) | Δτ ≈ 0 en piloto | rama de paper negativo prevista | no aborta: cambia claims |
| Dependencia de parametrización | media | alto | drift > 20 % en ataque D | familia B canónica; reportar A como negativa | si TODAS las familias fallan ⇒ H5 es el resultado |
| Dependencia del probe set | media | medio | sensibilidad ×4 probes | probe canónico congelado + sensibilidad prereg | señal solo con 1 probe ⇒ degradar claims |
| Inestabilidad Monte Carlo | media | alto | ICC < 0.9 | n_δ→128; excluir features no fiables antes de outcomes | ICC < 0.7 tras duplicar ⇒ recortar diccionario o parar (ESC) |
| Costo excede presupuesto | baja-media | medio | registry GPU-h vs tier | colas con resume; recortes preplanificados (familia A→submuestra) | > +20 % tier ⇒ ESC |
| Correlaciones espurias por confounders | alta | alto | B0 ≈ full en cadena | cadena B0→J obligatoria; mixed models; matched-loss | señal no sobrevive B1 ⇒ reportarlo como hallazgo |
| Selección post hoc de escala | media | alto | revisión de prereg | grid congelado; P3 compara con selección interna en folds | endpoint que requiera σ elegido en test ⇒ inválido |
| Métricas redundantes entre sí | alta | bajo | correlaciones inter-feature | E4 (suficiencia) lo convierte en resultado | — |
| Sin transferencia (E3 ≤ 0) | media | medio | Fase 3 | resultado publicable (H5) | — |
| Uso accidental de test | baja | crítico | tests AST + lockbox | guards §4.7; revisión en GNG-2/3 | contaminación ⇒ invalidar y re-derivar con celdas limpias (ESC) |
| Bug en HVP/Lanczos | media | alto | test vs Hessiano analítico | T11 valida contra casos exactos | — |
| Resultados no reproducibles | baja | crítico | T28 falla | determinismo + linaje | bloquea envío hasta resolver |
| Sobreinterpretación causal | media | alto | auditoría claims | §13.5 + checklist prohibidos | GNG-3 bloquea |
| ΔL≈0 numéricamente indistinguible a σ chico | media | medio | Fase 0 test cancelación | fp64; σ mínimo del grid ajustable (nivel 2) | — |

---

## 12. Go/no-go gates

- **GNG-0 (tras T10):** error MC < 1e-3 en cuadrático; convergencia ∝ n_δ^{−1/2}; simetrías exactas verdes; CDFs monótonas. Falla persistente ⇒ ESC (bug conceptual).
- **GNG-1 (tras T18; decide el control científico).** **Obligatorios:** G1 fiabilidad — mediana ICC de features v1 ≥ 0.9 y ≥ 80 % ≥ 0.8 (tras posible n_δ=128); G6 costo — perfil ≤ 30 % del costo de training por modelo. **Al menos 2 de:** G2 multiescala — ≥ 2 pares de escalas con correlación inter-feature homóloga |ρ| < 0.7 (las escalas no son redundantes); G3 incremental — Δτ(J vs M) ≥ +0.05 con IC95 > 0 en ≥ 1 arquitectura y ≥ 0 en la otra, O P2 provisional ≥ 0.15 (q < 0.05) sin inversión de signo; G4 reparametrización — drift mediano de features top ≤ 20 % en familia B bajo simetrías exactas; G5 localización — la señal no vive solo en σ ∈ {0.5, 1.0}. **Salidas:** GO (todo lo anterior) → P2 completo; **PIVOT-NEG** (G1+G6 sí, G3 no con potencia adecuada) → estudio principal reducido ~60 % para confirmar el negativo con transferencia (el preprint se reorienta a auditoría negativa); **STOP-TÉCNICO** (G1 falla tras n_δ=128) → ESC: recortar diccionario o rediseñar estimador; el preprint puede quedar como nota metodológica de fiabilidad.
- **GNG-2 (T21, decide el control científico):** prereg completo; constantes fijadas solo con DEV; re-auditoría de novedad sin hit directo; leakage tests verdes; fiabilidad confirmada en ResNet-18.
- **GNG-3 (T27, decide el control científico):** claims matrix 100 % cubierta; endpoints tal como prereg; controles negativos reportados; afirmaciones prohibidas ausentes; T28 verde. Bloquea T29–T30.
- **Reformular/parar (criterios de partida del proyecto, operacionalizados):** perfil ≈ función determinista del Hessiano (ρ > 0.95 con {λ_max, tr(H)} en DEV) ⇒ eliminar claim de novedad de ΔL-profile y centrar en d_f/conjunta; escala útil solo elegible con test ⇒ inválido por construcción (P3 usa folds internos); señal desaparece entre seeds (ICC outcome-level < 0.5) ⇒ PIVOT-NEG; drift > 50 % bajo simetrías en TODAS las familias ⇒ H5 como resultado principal; no mejora sobre 2 cuantiles (E4: k* ≤ 2) ⇒ H4 como resultado principal (útil); funciona solo en 1 configuración ⇒ claims condicionales estrictos; costo ≫ baselines sin señal ⇒ conclusión "no se justifica el costo" (publicable); literatura elimina el experimento esencial ⇒ ESC-novelty.

---

## 13. Paper outline

1. **Título definitivo (result-agnostic):** *Do Multiscale Joint Loss–Function Stability Profiles Add Predictive Information About Neural Network Generalization? A Preregistered Audit*. (Variante si H1+H2 fuertes: *Beyond Scalar Flatness: …*.)
2. **Abstract provisional (~170 palabras, con placeholders):** Scalar flatness metrics are fragile and only weakly predictive of generalization. We construct multiscale joint loss–function stability profiles: distributions of (ΔL, d_f) under parameter perturbations at multiple scales, retaining the joint structure that separates loss-sensitive-but-function-preserving directions from functionally diverse low-loss directions. In a preregistered audit over [N] models spanning [3] datasets, [3] architectures, [2] optimizers and [3] loss functions, we quantify the out-of-sample incremental predictive value of profile features for generalization gap and calibration over a battery of [17] baselines including Hessian spectra, sharpness, local entropy, local volume and single-scale functional stability, with Monte Carlo reliability control, exact-reparameterization fragility attacks, and frozen-metric transfer across architectures and datasets. We find [RESULT-1: increment/no increment], [RESULT-2: scale structure], [RESULT-3: sufficiency of k simple statistics], [RESULT-4: fragility/transfer]. [CONCLUSION conditional on branch]. All results, including negative ones, are reproducible from released code and artifacts.
3. **Secciones (mapa a los 30 entregables obligatorios):** 1 Introducción (contribuciones numeradas + declaración de contribuciones) · 2 Related work (actualizado a la fecha de envío, §2 de este plan) · 3 Formulación matemática (objeto, estimandos) · 4 Metodología (perturbaciones, distancias, features, fiabilidad) · 5 Diseño experimental (población, splits, DEV/LOCKBOX, prereg) · 6 Plan estadístico · 7 Resultados (P1–P3, cadena B0→J, transferencia) · 8 Sensibilidad (probe, distancia, familia, BN) y controles negativos · 9 Limitaciones · 10 Discusión · 11 Conclusiones · Apéndices (desviaciones, tablas completas, reproducción).
4. **Figuras:** F1 esquema del perfil conjunto + cuadrantes (con anclas conceptuales: espuria/diversidad); F2 perfiles conjuntos de dos modelos matched-train-loss con gap distinto; F3 fiabilidad (ICC vs n_δ); F4 forest plot de Δτ por estrato y conjunto de features (cadena B0→J); F5 señal por escala (E1 vs log σ); F6 ataque de reparametrización (drift por familia); F7 curva de suficiencia (Δτ vs top-k); F8 transferencia (4 protocolos). **Tablas:** T1 población de modelos; T2 endpoints primarios prereg vs obtenidos; T3 batería completa de baselines e incrementos; T4 sensibilidad; T5 controles negativos + fragilidad.
5. **Claims permitidos por escenario:** H1+H2 confirmadas ⇒ "los perfiles conjuntos multiescala aportan información incremental de tamaño [x], transferible a [y]" (nunca "explican"); H1 sin H2 ⇒ "una escala bien elegida basta"; H4 ⇒ "dos/tres cuantiles capturan ≥95 % — recomendamos la versión barata"; H3 ⇒ claims condicionales por régimen (con IC de interacciones); H0 ⇒ "tras controles, no hay información incremental medible (MDE = [x]) — las métricas distribucionales no se justifican frente a su costo"; H5 ⇒ "la familia de medidas es frágil a parametrización/probe — auditoría requerida en trabajos futuros". Prohibidos en toda rama: §2.5.
6. **Categorías arXiv:** cs.LG primaria; stat.ML secundaria (opcional cond-mat.dis-nn). **Venue post-preprint (memo T30):** resultado fuerte ⇒ TMLR o ICLR/NeurIPS siguiente ciclo; condicional/negativo ⇒ TMLR (claims-based review) o DMLR, + workshop (HiLD @ ICML o "I Can't Believe It's Not Better") para visibilidad.

---

## 14. First executable milestone (M0)

**Tickets:** T00 → T08 + T10 (omitibles en M0: T05 parcial — solo acc/NLL). **Demostración de extremo a extremo:** 4 runs FMNIST-MLP (2 celdas × 2 seeds, 10 épocas) → perfiles A+B completos → `artifacts/profiles/*.parquet` → 1 figura de perfil conjunto + informe Fase 0 con GNG-0 verde. **Comandos:** `make setup && make test && make smoke && make phase0`. **Criterio de éxito:** suite completa verde incluyendo leakage guards y simetrías; perfil de 1 modelo en < 3 min GPU; GNG-0 PASS. **Presupuesto:** < 2 GPU-h, ~1-2 días de trabajo. Desbloquea la Fase P1 completa.

---

*Fin del plan canónico v1.0. Cambios a secciones FROZEN/§5/§12 requieren escalamiento (nivel 3) y quedan registrados en docs/deviations.md.*
