# Chest CT compatibility checks

**Decision so far** — use NLST screen-negative participants as candidate controls. Compatibility remains unresolved. The pilot scores measure how easily the groups can be distinguished. They do not estimate four-class accuracy.

## What the pilots found

[Pilot 1](../LUNG1_Colab_Pilot.ipynb) compared 15 LUNG1 tumor slices with 15 IQ normal images. The source probe achieved 100% balanced accuracy against a 50% majority baseline. The small sample and the overlap between source and diagnosis limit what this tells us.

[Pilot 2](../LUNG1_Colab_Pilot_V2.ipynb) used 51 LUNG1 patients (17 per histology), 51 IQ normal and 51 IQ malignant images, and 12 NLST controls. The table shows mean balanced accuracy across three cross-validation seeds, before matching. Each comparison sampled equal numbers from both groups.

| Comparison | Per group | Raw | Crop | Scale | Smooth |
|---|---:|---:|---:|---:|---:|
| LUNG1 vs IQ normal | 51 | 95.8% | 86.3% | 90.8% | 91.5% |
| LUNG1 vs IQ malignant | 51 | 89.9% | 81.7% | 89.5% | 90.8% |
| LUNG1 vs NLST | 12 | 100% | 88.9% | 97.2% | 95.8% |
| IQ normal vs NLST | 12 | 100% | 95.8% | 98.6% | 100% |
| IQ normal vs IQ malignant | 51 | 80.1% | 79.7% | 78.1% | 59.8% |

The stages are cumulative. Cropping helped most across sources. Even after matching on apparent lung area, cropped LUNG1 vs NLST scored 90.3%. LUNG1 and IQ malignant remained distinguishable despite both groups containing cancer. This suggests differences in acquisition, case mix or slice selection. The final row compares labels within IQ, so lower scores there may mean useful detail was lost.

All 51 LUNG1 body masks covered all annotated tumor pixels before resizing. Visual review still caught a missing lung in IQ malignant case 44. Zero processing exceptions did not guarantee a good crop.

## Why these checks

- **Brightness, contrast, dark pixel fraction, border brightness and texture** test whether simple image properties can separate groups without learning tumor shape.
- **Balanced accuracy** averages the two recalls. Always predicting one group gives 50%. **Macro F1** weights each group's precision and recall equally. **ROC-AUC** measures ranking across thresholds. A chance ranking scores 0.5.
- **Accuracy and majority baseline** show what can be achieved by predicting the larger group. Pilot 1 also reported each group's recall to expose one-sided predictions and average precision to summarize precision across recall levels.
- **Matching** compares images with similar apparent lung area. V4 also compares physical crop width and tests whether pixel spacing and slice thickness alone identify the source. Small matched subsets can be unrepresentative.
- **Patient IDs, duplicate checks, alignment and visual review** help catch leakage, incorrect slice references and clipped anatomy. Repeated seeds reuse patients and do not provide independent validation.

## Why NLST for V4

[NLST](https://www.cancerimagingarchive.net/collection/nlst/) provides patient IDs, DICOM scans and screening history. We require three screens coded 1 and no recorded cancer year. See the [NCI screening dictionary](https://cdas.cancer.gov/files/download/vi4qsrq5mc/participant.dictionary.d021326.pdf). This is a proxy for the normal class. The [IQ images](https://data.mendeley.com/datasets/bhmdr45bh2/3) lack verified patient grouping in our pipeline. Their slightly lower cropped score does not settle the comparison.

[V4](../Lung_CT_V4.ipynb) targets 51 [LUNG1](https://www.cancerimagingarchive.net/collection/nsclc-radiomics/) patients and 51 NLST controls. It keeps a fixed lung window and rectangular crop without percentile scaling or smoothing. Inspect the new crops and scores before training. LUNG1 slices are selected by tumor size and NLST slices by instance position. Neither matching nor patient splitting removes this difference. Link NLST cancer records to the correct scans and lesions before using them as same-source cases. Reserve new patients for final testing.

The CSV and JSON files here are aggregate outputs from the original Colab ZIPs. V2 metrics include both matched and unmatched runs. No individual scan files or patient manifests are included.

### V4 download test

A local FAST run completed 9 LUNG1 cases and 9 NLST controls without processing errors. Five pairs met both tolerances. Mean balanced accuracy fell from 100% to 77.8% after cropping. Spacing and thickness alone separated all 18 samples. Some scanner bed edges remain visible. These [small-run scores](v4_smoke_metrics.csv) are preliminary. The full Colab comparison is pending.
