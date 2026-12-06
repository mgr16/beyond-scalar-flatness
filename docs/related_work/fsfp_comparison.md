# Comparación con FSFP (OpenReview `CgwJ12dkiT`)

Entregable de ESC-004 D10.2: definición exacta de FSFP y comparación con las baselines escalares de
estabilidad funcional de B3. Fuente: PDF de 45 páginas obtenido de OpenReview el 2026-12-06 y leído
completo. El registro de novedad está en `docs/novelty_recheck.md`.

## Identificación

- **Título:** *Prediction Stability as a Function-Space Proxy for Flat Minima*.
- **Autores:** anónimos (revisión doble ciego). **Estado:** en revisión en TMLR.
- **Código:** el texto dice que se entrega como material suplementario de la revisión; no hay
  enlace público.

## Qué propone

FSFP (*Function-Space Flatness Proxy*) es un regularizador de entrenamiento, no una medida para
predecir la generalización (§4, algoritmo 1):

1. Para un mini-batch con logits Z (n × k), se generan T ensayos Z̃⁽ᵗ⁾ = Z + σ⁽ᵗ⁾, con
   σ⁽ᵗ⁾ ~ N(0, ε² I) independiente por ejemplo y por clase (ec. 6).
2. Δ⁽ᵗ⁾ cuenta los cambios de la clase predicha (ec. 7) y se elige t* = argminₜ Δ⁽ᵗ⁾, el ensayo más
   estable (ec. 8).
3. R_flat = máxⱼ |(1/n) Σᵢ σᵢⱼ⁽ᵗ*⁾ · p_θ,ⱼ(xᵢ)|, con p_θ = softmax(Z) (ec. 9).
4. La pérdida es L_CE + λ·R_flat, con ε = 0,1, T = 20 y λ ∈ {0,3; 0,5} (§4.5 y §5).

Perturba logits, no pesos, y a una sola escala. Es invariante a reparametrizaciones porque solo
depende de las salidas (proposición 2).

## Qué evalúa y qué no

- Compara FSFP con SGD y SAM en ResNet-18 y ResNet-50 sobre CIFAR-100 sin aumentación (5 semillas
  por método), con comprobaciones en ResNet-50/CIFAR-10, VGG11-BN y WRN-16-4. Mide accuracy de test,
  NLL, ECE, sharpness absoluta y normalizada y, en el apéndice C.6, la norma de Fisher-Rao.
- No predice la generalización a partir de ninguna medida. En §3.3 enuncia como hipótesis que la
  estabilidad de las predicciones sirve también de predictor de generalización, pero no lo evalúa.
- No reclama mejora de calibración: la diferencia de ECE frente a SGD no es significativa y el texto
  dice que no es una contribución.
- El apéndice A.4 retira un corolario y un teorema PAC-Bayes de versiones anteriores, y el A.7
  retira un lema que el texto reconoce como falso.

## Apéndice C.8: lo más cercano a BSF

- **Población:** 30 ResNet-18 en CIFAR-10 con SGD y sin aumentación; learning rate ∈ {0,01; 0,03;
  0,1; 0,3; 1,0} × batch ∈ {64, 128, 256} × 2 semillas; 60 épocas, weight decay 5·10⁻⁴.
- **Medidas por modelo:**
  - sharpness normalizada (algoritmo 4): (máx L(w + δ) − L(w)) / L(w) sobre N = 50 perturbaciones
    δ_p = ε · (ν/‖ν‖₂) · ‖p‖₂ por tensor de parámetros, con ν ~ N(0, I) y ε = 0,01;
  - flip rate: tasa media de cambio de predicción entre el modelo limpio y el perturbado;
  - logit variance: diferencia cuadrática media de logits entre el modelo limpio y el perturbado.
- Los dos indicadores funcionales se miden «bajo el mismo estilo» de perturbación de pesos y en
  hasta 10 lotes de test. El texto no dice si usan las mismas extracciones de ruido que la
  sharpness.
- **Análisis:** solo correlaciones entre sharpness e indicadores (tabla 39): Pearson r = 0,506 y
  Spearman 0,402 con el flip rate; Pearson 0,695 y Spearman 0,685 con la logit variance. No las
  relaciona con la generalización, aunque la tabla 40 lista la accuracy de test de cada modelo.

## Comparación con la batería de BSF

Las baselines escalares de BSF se derivan de las filas del perfil de la familia B (relativa por
capa, δ_l = σ · (‖θ_l‖₂/√d_l) · ε_l), en el σ_mid de cada estrato (0,1 en la CNN y 0,5 en el MLP),
con 64 direcciones, réplica 0, sobre el probe canónico de 1024 inputs sin etiquetas (FROZEN-03).

| Medida FSFP | Qué perturba | Escala | Datos | Análogo en BSF |
|---|---|---|---|---|
| R_flat | logits, ruido por ejemplo y clase | ε = 0,1; T = 20 | mini-batch de entrenamiento | ninguno |
| Flip rate (C.8) | pesos, normalizado por tensor | ε = 0,01 | test | `baseline_functional_disagreement_sigma_mid` |
| Logit variance (C.8) | pesos, normalizado por tensor | ε = 0,01 | test | ninguno escalar; `l2_logits` en M |
| Sharpness normalizada (C.8) | pesos, normalizado por tensor | ε = 0,01; N = 50 | no indicado | `baseline_expected_sharpness_sigma_mid` |

Notas:

- La perturbación de C.8 y la familia B fijan la norma de la perturbación en proporción a la norma
  del tensor o de la capa. Difieren en la agrupación de parámetros y en que la norma de B es la
  esperada, no exacta. La escala de C.8 (ε = 0,01) está en la rejilla de la familia B, así que sus
  resúmenes marginales a esa escala ya entran en M.
- `l2_logits` es la media, sobre el probe, de la norma L2 del cambio de logits centrados por
  ejemplo. La logit variance de C.8 es una diferencia cuadrática, sin centrado declarado. Las dos
  miden la magnitud del cambio de logits, pero no son la misma cantidad.
- La sharpness normalizada de C.8 toma un máximo relativo a L(w); la expected sharpness de BSF es
  una media absoluta. La sharpness de peor caso adaptativa de B2 es la más cercana en espíritu.
- BSF nunca usa inputs de test para las features ni para las baselines.

## Conclusión (D10.2)

FSFP difiere de forma sustantiva de las baselines escalares de B3:

- R_flat es un regularizador sobre ruido en los logits, no una medida de estabilidad bajo
  perturbación de pesos.
- De las medidas del apéndice C.8, el flip rate ya tiene análogo en B3, pero la magnitud del cambio
  de logits no tiene ninguno.

La enmienda AMD-004 (DEC-020) añade a B3 la media de `l2_logits` en σ_mid y deja R_flat como
opción de baja prioridad.
