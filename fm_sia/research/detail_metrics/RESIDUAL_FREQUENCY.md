# Paired frequency readouts for corneal power-map residuals

Let `d = prediction − (P+M)` and `r = measured postoperative map − (P+M)` in diopters. Use the native 128×128 FRONT grid at 0.1 mm spacing. Score the fixed central crop `[32:96, 32:96]` only when both observations are valid at all 4,096 pixels. Use the same accepted eyes for all methods, frequencies and controls. No interpolation, filling or per-band crop choice is needed. In the native crop the scanner vertex is at index `(64,64)`; the window center is `(63.5,63.5)`. With X increasing right and Y up, the sampled ranges are −3.2 to 3.1 mm and −3.1 to 3.2 mm, respectively. The analysis footprint is 6.4 mm wide on the DFT grid.

For each patch and residual separately, compute the mean `μ = sum(W·field)/sum(W)`, where `W` is the separable symmetric Hann taper. Transform the actual array `W·(field−μ)` with the orthonormal two-dimensional DFT. The taper normalization for every spectral sum is `sum(W²)`. The mean `μ` removes the zero-frequency coefficient after tapering. Report a separate scalar DC diagnostic using `μ_r, μ_d` as the reference and prediction. Its squared error is `(μ_r−μ_d)²`. Parseval is checked only for the actual demeaned, tapered arrays. The diagnostic DC and AC energies do not form an unwindowed image MSE.

The DFT spacing is 0.15625 cycles/mm. Angular wavenumber in radians/mm is `2πf` and the normalized lattice frequency is `0.1f` cycles/pixel.

| Readout | Radial frequency in cycles/mm |
|---|---|
| Low | `0 < f < 0.625` |
| Mid | `0.625 ≤ f < 1.25` |
| High | `1.25 ≤ f < 2.5` |
| Finest | `2.5 ≤ f ≤ 5` |
| Corner diagnostic | `f > 5`, only modes present in the square DFT |
| Prespecified detail summary | `1.25 ≤ f ≤ 5` |

The four bands and the corner diagnostic partition the nonzero bins. The corner has incomplete angular support and is excluded from the detail summary. Tapering mixes neighboring frequencies. Both the nominal radial ranges and the resulting comparison concern the sampled, tapered maps.

Within a band, sum `R=|r̂|²`, `A=|d̂|²`, and `C=Re(d̂ conjugate(r̂))`, each divided by `sum(W²)`. Report `A/R` for marginal energy and `C/sqrt(AR)` for signed complex alignment, along with squared error `R+A−2C`, net improvement `2C−A` in D², and skill `(2C−A)/R` against the zero residual from P+M. Use `(2C−A)/R_all_AC` to express each band's contribution to the total tapered AC skill. Denominators at or below `10⁻²⁴ D²` are undefined. The scalar DC has no phase-control or AC-share result.

Fix 32 real Gaussian white-noise fields at seed 2048, take the unit phases of their DFTs, and multiply each prediction spectrum by those phases. The perturbations preserve each coefficient magnitude and conjugate symmetry, including single real bins. Reuse the same bank for all eyes and methods. Mean phase-perturbed skill is computed exactly from the mean cross-energy over this bank. Its theoretical expectation over phases is `−A/R`, and the paired phase advantage is the original skill minus the fixed control skill. Agreement above the phase control indicates recovery in matching locations at a given frequency under this representation. Positive skill additionally requires that the aligned energy outweigh the cost of the prediction. This readout is inspired by Fourier ring correlation applied to independent measurements in imaging, with no resolution cutoff or independence claim for prediction and truth. [Nieuwenhuizen et al.](https://www.nature.com/articles/nmeth.2448) · [van Heel and Schatz](https://pubmed.ncbi.nlm.nih.gov/16125414/)

Average eye energies within patient, average patients within fold, then compute fold ratios and average the three folds equally. Use 2,000 patient-cluster percentile resamples with seed 78, sharing multiplicities across all arms, controls, bands and repeat appearances of a patient within the same partition. Show available eyes, patients and missing windows. Keep Validation and frozen Test separate. Report the prespecified detail summary as the primary readout. Individual bands, the corner, and DC provide descriptive decomposition with pointwise intervals.

For the frozen archive comparison, score the original FM-SIA (000), the initial 012 joint model and the original image-only FNO, with P+M as their shared zero-correction control. M comes from the saved full-training-fold 066 normalizations. Conventional whole-map, high-pass and perceptual results for these archives were already known when these windows and bands were fixed. The band readouts use the same three patient folds and independently report coverage for the complete central patches. Their interpretation is conditional on that coverage.
