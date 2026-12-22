# Lung CT review · V5

[Open the Streamlit app](https://lung-ct-agentic-rag.streamlit.app/)

This research demo scores one axial CT slice for evidence of an annotated primary tumor. It combines a ResNet18 and ResNet34 ensemble with a predicted outline, a mask marker and shift-averaged Grad-CAM.

## Run locally

Use a Python 3.11 or 3.12 virtual environment in the project root.

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8515
```

Open http://127.0.0.1:8515. Keep the two checkpoint files and the six public examples together in `src/models/v5`. The app checks both checkpoint hashes before inference.

## Project layout

- `app.py` starts Streamlit. The visual assets live in `src/frontend`.
- `src/models/v5` contains both checkpoint files and the example slices. `src/locator_v5.py` runs inference and Grad-CAM.
- `src/agents` runs the LangGraph workflows. `src/rag/knowledge_base` contains the reference passages and saved summaries.
- `src/tests` contains the checks. Local experiments, demonstration files and documents live separately under `Experiments`, `Data` and `Documents` when available.

## Try the demo

- LUNG1-137 slice 1 shows a flagged case with both localization points inside its expert outline. Slice 2 has an empty reference and a below-cutoff score.
- LUNG1-004 slice 1 shows a case where Grad-CAM peaks outside the expert contour. Slice 2 illustrates a missed annotation.
- Upload one de-identified single-frame axial MONOCHROME2 CT DICOM with orientation, slope and intercept. Remove embedded identifying text first. DICOM is preferred. Experimental 8-bit PNG and JPG/JPEG uploads should show a full axial slice without overlays. Image type and original CT intensities cannot be verified for exports. Their predictions and localization can be unreliable.
- Test with `python -m unittest discover -s src/tests -p test_v5.py` in the environment. The six public examples are from [NSCLC-Radiomics](https://doi.org/10.7937/K9/TCIA.2015.PF0M9REI). Training also used [NSCLC Radiogenomics](https://doi.org/10.7937/K9/TCIA.2017.7hs46erv).

## Reading the results

The 0.30 slice cutoff and 0.34 mask threshold are from the V5 checkpoint. The score is uncalibrated. The displayed localization combines five aligned Grad-CAM views with a separately predicted contour and a marker inside the largest mask component. Small shifts check stability. Consistency warnings are heuristics. The model cannot identify a cancer subtype or rule out cancer. Treat this as educational software.

LangGraph runs input validation, V5 inference, consistency checks, local retrieval, supervision, explanation, verification and reporting. The image workflow uses local evidence and checked text. An optional Groq supervisor receives only workflow stage, match counts and allowed actions. The separate reference search may send general queries and public passages to a configured provider. Keep personal data out of queries. For offline use leave AI credentials unset and keep the local reference model cache. Rebuild missing reference models with `python -m src.rag.models`. Use a private .env file for optional GROQ_API_KEY and RAG_MODEL settings.

The demo includes selected successes and errors. The evaluation unit is a slice. The original 344 held-out slices yielded 86.0% accuracy. On 124 selected external slices from 31 [RIDER patients](https://doi.org/10.7937/tcia.2020.jit9grk8), accuracy was 75.8%.


## Source and use

The examples are windowed and resized CT slices with reference contours from Aerts HJWL et al. (2014), [NSCLC-Radiomics, version 4](https://doi.org/10.7937/K9/TCIA.2015.PF0M9REI), The Cancer Imaging Archive, [CC BY-NC 3.0](https://creativecommons.org/licenses/by-nc/3.0/). Use these examples for noncommercial education. An empty primary tumor mask describes only that slice.
