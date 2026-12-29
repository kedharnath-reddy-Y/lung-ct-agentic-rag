# Spectrum · Four-class lung CT classification

[Open the Streamlit app](https://lung-ct-agentic-rag.streamlit.app/) · [View the Kaggle notebook](Kaggle_ResNet50_Colab.ipynb) · [Review the evidence audit](RAG_AUDIT.md)

Upload a single de-identified chest CT image. The app compares **adenocarcinoma**, **large cell carcinoma**, **normal** and **squamous cell carcinoma**. The dark interface shows four scores, the input with optional Grad-CAM, expandable workflow details and linked evidence when appropriate. Normal results omit Grad-CAM throughout. Other results include a heatmap only when a positive signal is available.

This is a student research demo. A score compares four training labels. It cannot establish a diagnosis, and a normal label on one slice cannot rule out cancer. Grad-CAM shows which pixels influenced a score. It cannot establish a tumor boundary.

## Run locally

Use Python 3.11 or 3.12 in a virtual environment.

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8515
```

Open http://127.0.0.1:8515. No training, Kaggle login, API key or model download is needed after cloning the repository and installing dependencies.

- Prefer a de-identified PNG or JPEG axial chest CT export, up to 4 megapixels and 8 MB. Use at least 96 pixels per side. The app checks for screenshot filenames and metadata, toolbar text, color overlays and similarity to training examples. These checks can miss screenshots and non-chest images or reject valid scans.
- Single-frame axial CT DICOM conversion is experimental. It requires orientation and rescale tags, rejects conflicting body-region tags and uses a fixed window. The Kaggle accuracy does not apply to DICOM scans.
- The app accepts uploads only. Local PNG examples under `Data/Kaggle/Classification examples/` remain available to the test suite.
- Use public or de-identified data only. The Streamlit server processes uploads in memory. The workflow does not write uploads or reports to disk.

## Checkpoint selection

Open the [Kaggle ResNet50 notebook](Kaggle_ResNet50_Colab.ipynb) to view the original figures and metrics. Run the first two code cells on CPU to load the verified checkpoint and define `predict()`. The third cell accepts an optional image path. Leave `TRAIN_FROM_SCRATCH = False` for the demo.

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

The [LangGraph supervisor](src/agents/global_supervisor.py) starts each review with a fresh [state](src/agents/agent_0_state.py). Each worker returns to the supervisor. The arrows below show which worker the supervisor calls next. Expand **Agent workflow** in Streamlit to see the actual run.

```mermaid
flowchart TD
    S[LangGraph supervisor] --> A[1. Validate image]
    A -->|Unsupported| X[Stop with an error]
    A --> B[2. ResNet50 and Grad-CAM]
    B --> C[3. Check uncertainty]
    C -->|Clear lead| D[4. Retrieve class background]
    C -->|Uncertain| U[4. Retrieve screening limits only]
    C -->|Below 50 percent| H[7. Report without selecting a class]
    D --> E[5. Explain scores and evidence]
    U --> E
    E --> F[6. Check wording and sources]
    F -->|Rejected summary| Q[Try an exact quote once]
    Q --> F
    F -->|Verified or evidence withheld| H
    H --> I[Audit text report]
    I -->|Complete| J[Streamlit results and downloads]
    I -->|Incomplete| K[Retry report once or stop]
```

### Uncertainty results

The existing rule requires a top score of at least 65%, a lead of at least 15 percentage points and entropy below 1.0 for class-specific background. Below 50% the supervisor skips class interpretation. Other uncertain results receive general screening information. These rules measure model uncertainty, not patient risk.

| Route | Validation images | Validation errors | Test images | Test errors |
|---|---:|---:|---:|---:|
| Class background | 49 | 6 | 207 | 7 |
| Screening limits | 10 | 2 | 44 | 18 |
| No class selected | 6 | 5 | 37 | 16 |

[Counts for presentation](src/models/kaggle/uncertainty.csv) compare the underlying highest score to the dataset label even on withheld results. The existing thresholds flagged 7 of 13 validation errors while flagging 16 of 65 images. The lowest group had 5 errors in 6 images. This supports caution but the group is small. Thresholds were kept fixed. On the test split 34 of 41 errors received warnings. The overall accuracy remains 247/288.

### Evidence and recovery

**Ask about lung cancer** works with or without an upload. Each question searches 54 local records. [Question answering](src/rag/questions.py) sends the current question and up to six relevant public passages to Groq. A second Groq call checks paragraphs against cited passages. Local checks reject invalid citations, unmatched numbers and some overstatements. These checks can miss mistakes. If generation fails, users can still read the closest sources. The last five questions are kept in the Streamlit session and cleared on upload changes. Avoid personal details. Short follow-ups can reuse previous public passages. Questions about the current label use locally selected public guides.

The [curated library](RAG_AUDIT.md) includes 24 [additional archived passages](src/rag/knowledge_base/background.json) and ten [evidence summaries](src/rag/knowledge_base/evidence.json) covering NCI education, NICE guidance and two screening trials. The original collection contains 15 NCI educational passages, three [American Cancer Society excerpts](https://www.cancer.org/cancer/types/lung-cancer/about/what-is.html) and two NICE recommendations. [Retrieval](src/rag/class_reference.py) ranks passages with TF-IDF, filters by topic and falls back to a direct lookup. The class determines which guideline is eligible.

- The three cancer labels use [NCI definitions](https://www.cancer.gov/types/lung/patient/non-small-cell-lung-treatment-pdq) and [NICE NG122 §1.2.11](https://www.nice.org.uk/guidance/ng122/chapter/Diagnosis-and-staging) on sample quality if clinicians take tissue.
- Normal describes similarity to the training examples. [NCI screening limits](https://www.cancer.gov/types/lung/patient/lung-screening-pdq) and [NICE NG12 §1.15.1](https://www.nice.org.uk/guidance/ng12) explain missed findings and review of clinical test results. Neither supplies an all-clear.
- Uncertain scores receive screening context only. When the model abstains, it skips medical references.

Run `python -m src.rag.build` to check the reviewed records offline. Source dates refer to the NCI update or NICE recommendation year. The review date records this project’s source check. Each entry has a fingerprint in `reviewed.json`. After checking a changed source, use `fingerprint(doc)` in `src/rag/build.py` to update just that entry. Changed records are withheld until reviewed.

The reasoning worker compares the two highest scores locally. The verifier checks the score explanation, source sentence, topic and approved paraphrases. This covers a fixed set of claims. It cannot validate a diagnosis or arbitrary generated medical claims. Unverified explanations are withheld. The PDF is the only download. If PDF generation fails, the results remain visible on screen.

Run `python -m src.rag.draft` to draft simpler wording with Groq for all public passages together. This prints drafts for review. For automatic class background, [the live generation step](src/rag/explanations.py) retrieves passages for all four public topics together. Groq synthesizes each guide and checks the paragraphs in a second pass. The app caches the public guides by library version, model and reading level and selects the matching one locally. If generation fails, the UI labels the reviewed fallback. Inconclusive and abstained results keep their limits.

Optional Groq routing through LangChain receives workflow metadata and evidence availability only. Use private environment variables or Streamlit secrets for `GROQ_API_KEY` and `RAG_MODEL`. Without Groq the supervisor uses local rules. No scan, label or score goes to the LLM.

## Verify

```sh
python -m unittest discover -s src/tests -v
```

Streamlit Cloud runs `app.py` from `codex/streamlit-preview`. Keep this branch synchronized with `main` when publishing a release.

The full Colab replay requires the original baseline ZIP under `Experiments/Classification/ResNet50 Baseline/Results/` and Kaggle test images under `Data/Kaggle/Images/test/`. Local-only tests skip when their inputs are absent.
