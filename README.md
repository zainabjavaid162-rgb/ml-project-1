# Detecting dataset shift in lumbar X-rays

**CS-871 Machine Learning · Zainab Javaid and Kanza · NUST**

When a hospital changes how it captures or labels images, can a monitoring system detect the change from a small batch? We compared five baseline approaches with a detector that combines statistical tests, ResNet-18 embeddings and classifier outputs.

## Run a data-free example

With Python 3.12 in a virtual environment, run

```bash
python -m pip install -r requirements.txt
python demo.py
```

The example generates a reference sample and an artificial batch. It tests the same batch twice, moving four embedding dimensions by two standard deviations on the second run. With the fixed seed, the adjusted p-value changes from about 0.359 to 0.006. Only the second batch raises an alert at 0.05. The demo exercises the statistical decision step. It does not train the image classifier or reproduce the clinical dataset results.

## Study design and results

We matched 1,616 images to 801 patients, keeping each patient's views together. We allocated 480 patients to the reference pool, 160 to shift development and 161 to evaluation. We simulated acquisition, view, label, concept and spurious correlation shifts at three strengths.

| Batch detection on the same 1,950 evaluation batches | Mean AUROC across five draws |
|---|---:|
| No verified target labels | 0.777 ± 0.027 |
| Up to 20 verified examples per batch | 0.866 ± 0.015 |

AUROC measures how well the detector separates shifted from unchanged batches. It does not measure osteoporosis diagnosis accuracy. Pure labelling changes can leave the input distribution unchanged, limiting what an unlabelled detector can see. These results come from simulations on one cohort, with repeated sampling and a recorded evaluation rerun.

## Code guide

- [Statistical tests and detector](src/detector.py) combines evidence with a Bonferroni correction. Logistic regression estimates shift type and ridge regression estimates severity.
- [Baseline detectors](src/detectors.py) provides comparison methods.
- [Shift construction](src/shifts.py) defines controlled experiments.
- [Data preparation and classifier helpers](src/common.py) covers patient splits and image processing.

For the original image pipeline, add src to your Python path and install the optional packages in requirements-study.txt. Training the full system requires separate data access and fitted models. This public code release excludes patient records, medical images, cached features and model checkpoints.

Dataset reference: Shi et al., [LUMOS](https://doi.org/10.1145/3746027.3758282), ACM Multimedia 2025.
