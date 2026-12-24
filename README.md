# Spectrum · Four-class lung CT classification

[Open the Streamlit app](https://lung-ct-agentic-rag.streamlit.app/)

Upload a single de-identified chest CT image. The app compares **adenocarcinoma**, **large cell carcinoma**, **normal** and **squamous cell carcinoma**. The dark interface shows four scores, the input beside Grad-CAM, a one-line workflow status and linked National Cancer Institute (NCI) explanations. Download a PDF, text report or Grad-CAM image.

This is a student research demo. A score compares four training labels. It cannot establish a diagnosis, and a normal label on one slice cannot rule out cancer. Grad-CAM shows which pixels influenced a score. It cannot establish a tumor boundary.

## Run locally

Use Python 3.11 or 3.12 in a virtual environment.

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8515
```

Open http://127.0.0.1:8515. No training, Kaggle login, API key or model download is needed after cloning the repository and installing dependencies.

- Prefer a de-identified PNG or JPEG axial chest CT export, up to 4 megapixels and 8 MB. A coarse check against training image patterns rejects some unrelated inputs. It cannot authenticate CT images.
- Single-frame axial CT DICOM conversion is experimental. It requires orientation and rescale tags and uses a fixed window. The Kaggle accuracy does not apply to DICOM scans.
- The app reads optional local PNG examples from `Data/Kaggle/Classification examples/`. Filenames supply the example labels only after inference. No Kaggle test images are included in Git.
- Use public or de-identified data only. The Streamlit server processes uploads in memory. The workflow does not write uploads or reports to disk.

## Checkpoint selection

The [Kaggle Chest CT-Scan Images](https://www.kaggle.com/datasets/mohamedhanyyy/chest-ctscan-images) Colab runs used the dataset folders and a duplicate audit. The three checkpoints were replayed on the same 288 retained test images.

| ResNet50 run | Correct | Test accuracy |
|---|---:|---:|
| Baseline, selected | 247/288 | 85.76% |
| Regularized | 241/288 | 83.68% |
| Border | 211/288 | 73.26% |

The baseline reached 99.39% training accuracy and 80.00% validation accuracy. Its test recall was 96/120 for adenocarcinoma, 48/51 for large cell, 26/27 for normal and 77/90 for squamous cell. The gap and repeated comparisons on the same **image-level** split limit generalization. Patient overlap is unknown. This is not an independent clinical evaluation.

A sensitivity check blacked out the outer 22 pixels on each edge of the 224 × 224 model input. This changed 41 of 288 predictions and reduced correct labels from 247 to 233. The model is sensitive to framing. This check alone cannot distinguish shortcuts from loss of relevant anatomy.

[Evaluation summary](src/models/kaggle/summary.json) · [Per-class results](src/models/kaggle/classification_report.csv) · [Training configuration](src/models/kaggle/model_config.json)

The [model service](src/model_service.py) verifies the checkpoint hash, loads the epoch 10 head and class order, and reproduces the Colab 224 × 224 RGB resize, normalization and temperature scaling. The 24 appearance templates are averaged clusters of coarse 20 × 20 patterns from the 492 retained training images. They do not vote on the class.

## Seven agents and a supervisor

[The LangGraph supervisor](src/agents/global_supervisor.py) gets control after each worker. It checks scores and images, limits retries, and withholds unsupported evidence. The active [classification workflow](src/agents/classification.py) uses these steps.

1. Check the uploaded image and remove metadata from rendered views.
2. Score all four labels with ResNet50 and compute Grad-CAM for the top label.
3. Flag uncertainty using score, entropy and the gap between the two leading classes.
4. Rank NCI patient passages with TF-IDF and match the predicted class and source page.
5. Retrieve a saved plain-language explanation keyed to the passage, or use a direct excerpt.
6. Check the class, citation, source wording and saved summary. This checks reference consistency, not the prediction.
7. Assemble a downloadable report with the same scores and evidence.

The reference library uses the NCI pages on [non-small cell lung cancer](https://www.cancer.gov/types/lung/patient/non-small-cell-lung-treatment-pdq) and [screening limitations](https://www.cancer.gov/types/lung/patient/lung-screening-pdq). Retrieval happens after classification. Cancer labels include general context on how tissue is examined, when the matching NCI passage is available. The normal label gets screening limitations. If the evidence check fails, the app keeps the scores and withholds the explanation. Scan evidence stays local to the app server. Optional Groq routing uses LangChain and receives only fixed workflow metadata and whether evidence is available. Set `GROQ_API_KEY` and `RAG_MODEL` in Streamlit secrets or a private local environment if desired. Without them the supervisor follows local rules. There is no live LLM generation from patient data.

The older V5 localization experiment remains available for regression checks. The app does not load its models.

## Verify

```sh
python -m unittest discover -s src/tests -v
```

The full Colab replay requires the original baseline ZIP under `Experiments/Classification/ResNet50 Baseline/Results/` and Kaggle test images under `Data/Kaggle/Images/test/`. Local-only tests skip when their inputs are absent.
