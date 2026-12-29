# Phase 2 · Passage relevance audit

[Corpus](src/rag/knowledge_base/nci.json) · [Four-class retriever](src/rag/class_reference.py) · [Verifier](src/agents/agent_6_verifier.py)

## Question answering

The 54 records include [24 archived passages](src/rag/knowledge_base/background.json) and ten additional [summaries](src/rag/knowledge_base/evidence.json). These cover [treatment options](https://www.cdc.gov/lung-cancer/treatment/index.html), [diagnosis](https://www.cancer.gov/about-cancer/diagnosis-staging/diagnosis), [non-small cell lung cancer](https://www.cancer.gov/types/lung/patient/non-small-cell-lung-treatment-pdq), [NICE investigations](https://www.nice.org.uk/guidance/ng122/resources/lung-cancer-diagnosis-and-management-pdf-66141655525573#page=11), and two screening trial abstracts, [NLST](https://pubmed.ncbi.nlm.nih.gov/21714641/) and [NELSON](https://pubmed.ncbi.nlm.nih.gov/31995683/). These studies concern screening populations and cannot validate this classifier. The library is curated locally and does not search the web at runtime.

## Automatic classification references

The [15 selected NCI passages](src/rag/knowledge_base/nci.json) cover the three definitions, screening limitations, CT images, diagnostic testing and the scope of non-small cell lung cancer. The 61 excluded entries remain out of scope. The 24 optional passages are searchable for general questions. Three [American Cancer Society excerpts](src/rag/knowledge_base/details.json) add a separate question for each cancer type. The [two NICE records](src/rag/knowledge_base/guidelines.json) carry separate recommendation numbers, dates and applicable labels.

| Model result | Educational content | Guideline scope |
|---|---|---|
| Adenocarcinoma | Original 52, relative frequency and tissue markers | NICE NG122 §1.2.11 when sampling |
| Large cell carcinoma | Original 51, possible locations and microscopy | Same sampling guidance |
| Squamous cell carcinoma | Original 50, main airways and needle biopsy | Same sampling guidance |
| Normal | Original 33 and 60, with a separate explanation of the dataset label | NICE NG12 §1.15.1 on clinician review of ordered tests |
| Uncertain | Original 33 and 34 only | No class-specific guidance |
| No class selected | No retrieval | None |

The dataset label and scores come from the model. The sources explain medical terms and clinical processes. No guideline endorses the classifier. The [NICE result review recommendation](https://www.nice.org.uk/guidance/ng12) is general safety guidance for suspected cancer. It sets no follow-up interval for this app.

## Phase 2A audit snapshot

Review scope is a plain-English educational report for one CT slice. These are relevance judgments, not a clinical validation or a recommendation to remove source material.

**15 core candidates** for short report excerpts, **24 optional** for separate explanations and **61 excluded** from recommended report use. The rows below document the original library. IDs refer to original positions, preserved as original_id on retained records.

## Original library before curation

The collection includes 31 NCI professional passages, 52 NCI patient passages and 17 USPSTF passages. Only the 52 patient passages enter the active search. All 100 texts are distinct, though some repeat sentences. Ranking and the direct retry returned the same sources for each tested topic. Six unique corpus entries passed through to the verifier across all topics.

| Route | Corpus IDs | Additional guidance |
|---|---|---|
| Adenocarcinoma | 52, 62 | NICE NG122 §1.2.11 |
| Large cell carcinoma | 51, 62 | Same sampling recommendation |
| Squamous cell carcinoma | 50, 62 | Same sampling recommendation |
| Normal | 33 | Screening background only |
| Inconclusive | 33, 34 | Screening background only |
| No class selected | None | Retrieval intentionally skipped |

## Recommendations from the original review

1. Define Normal using the project’s dataset documentation. Explain that the slice resembles examples labeled Normal. Keep screening risks separate from model performance. Use the project evaluation for uncertainty and Grad-CAM limitations.
2. Keep the three definitions distinct. Add short scope and diagnostic context from 1, 7, 49 and 71. Use 60 to explain a single slice. Split mixed passages and remove figure captions before indexing.
3. Store guideline organization, ID, section, source date, review date and applicability alongside each passage. The current records have only source, URL and text. The active [NICE recommendation](https://www.nice.org.uk/guidance/ng122/chapter/Diagnosis-and-staging) is a separate code constant about samples taken during diagnostic workup. It does not prescribe a biopsy based on this app.
4. Keep [USPSTF screening guidance](https://www.uspreventiveservicestaskforce.org/uspstf/recommendation/lung-cancer-screening) separate from subtype reporting. Distinguish [NCI definitions](https://www.cancer.gov/types/lung/patient/non-small-cell-lung-treatment-pdq) and [screening education](https://www.cancer.gov/types/lung/patient/lung-screening-pdq) from recommendations.
5. Before editing the corpus, update retrieval and verification together. Exact URL fragments and sentence matches currently gate results. Add tests for missing sources, altered text, wrong classes and unsupported recommendations.

## All 100 passages

IDs are one-based positions in the audited JSON. Links point to the stored sections. Active means returned by the four-class workflow, sometimes as a single sentence.

| ID | Source section | Active | Relevance | Reason or proposed use |
|---:|---|---|---|---|
| 1 | [Non-small cell lung cancer (NSCLC)](https://www.cancer.gov/types/lung/hp/non-small-cell-lung-treatment-pdq#_484192) | — | Core | Groups all three cancer labels under NSCLC. Explain the scope without suggesting the classes cover every disease. |
| 2 | [Anatomy](https://www.cancer.gov/types/lung/hp/non-small-cell-lung-treatment-pdq#_14_toc) | — | Optional | Origin of two subtypes. Never infer a subtype from location alone. |
| 3 | [Pathogenesis](https://www.cancer.gov/types/lung/hp/non-small-cell-lung-treatment-pdq#_48565_toc) | — | Exclude | Precancerous changes and technical pathology terminology outside the four labels. |
| 4 | [Pathogenesis](https://www.cancer.gov/types/lung/hp/non-small-cell-lung-treatment-pdq#_48565_toc) | — | Exclude | Precancerous changes and technical pathology terminology outside the four labels. |
| 5 | [Diagnosis](https://www.cancer.gov/types/lung/hp/non-small-cell-lung-treatment-pdq#_47_toc) | — | Core | Separate confirming a diagnosis from determining extent. Omit treatment planning. |
| 6 | [Diagnosis](https://www.cancer.gov/types/lung/hp/non-small-cell-lung-treatment-pdq#_47_toc) | — | Core | Show that CT is only one part of an assessment. Avoid prescribing tests. |
| 7 | [Diagnosis](https://www.cancer.gov/types/lung/hp/non-small-cell-lung-treatment-pdq#_47_toc) | — | Core | Explain why pathology review matters for typing. Remove therapy details. |
| 8 | [Squamous cell carcinoma](https://www.cancer.gov/types/lung/hp/non-small-cell-lung-treatment-pdq#_48569_toc) | — | Optional | Squamous cell background. Omit smoking assumptions and incidence trends. |
| 9 | [Adenocarcinoma](https://www.cancer.gov/types/lung/hp/non-small-cell-lung-treatment-pdq#_454_toc) | — | Optional | Adenocarcinoma can have varied patterns. Simplify the technical discussion. |
| 10 | [Adenocarcinoma](https://www.cancer.gov/types/lung/hp/non-small-cell-lung-treatment-pdq#_454_toc) | — | Exclude | Historical classifications and detailed variant lists could confuse the dataset labels. |
| 11 | [Adenocarcinoma](https://www.cancer.gov/types/lung/hp/non-small-cell-lung-treatment-pdq#_454_toc) | — | Exclude | Historical classifications and detailed variant lists could confuse the dataset labels. |
| 12 | [Adenocarcinoma](https://www.cancer.gov/types/lung/hp/non-small-cell-lung-treatment-pdq#_454_toc) | — | Exclude | Historical classifications and detailed variant lists could confuse the dataset labels. |
| 13 | [Large cell carcinoma](https://www.cancer.gov/types/lung/hp/non-small-cell-lung-treatment-pdq#_459_toc) | — | Exclude | Specialist variant taxonomy. Avoid conflating distinct entities with the large cell dataset class. |
| 14 | [Large cell carcinoma](https://www.cancer.gov/types/lung/hp/non-small-cell-lung-treatment-pdq#_459_toc) | — | Exclude | Specialist variant taxonomy. Avoid conflating distinct entities with the large cell dataset class. |
| 15 | [Neuroendocrine tumors](https://www.cancer.gov/types/lung/hp/non-small-cell-lung-treatment-pdq#_468_toc) | — | Exclude | Neuroendocrine categories and prognosis are outside scope. |
| 16 | [Neuroendocrine tumors](https://www.cancer.gov/types/lung/hp/non-small-cell-lung-treatment-pdq#_468_toc) | — | Exclude | Neuroendocrine categories and prognosis are outside scope. |
| 17 | [Clinical Presentation](https://www.cancer.gov/types/lung/hp/non-small-cell-lung-treatment-pdq#_48567_toc) | — | Optional | Incidental findings and symptoms, only for separate educational questions. |
| 18 | [Clinical Presentation](https://www.cancer.gov/types/lung/hp/non-small-cell-lung-treatment-pdq#_48567_toc) | — | Exclude | Complications, spread and examination findings cannot be inferred from the model. |
| 19 | [Clinical Presentation](https://www.cancer.gov/types/lung/hp/non-small-cell-lung-treatment-pdq#_48567_toc) | — | Exclude | Complications, spread and examination findings cannot be inferred from the model. |
| 20 | [Clinical Presentation](https://www.cancer.gov/types/lung/hp/non-small-cell-lung-treatment-pdq#_48567_toc) | — | Exclude | Complications, spread and examination findings cannot be inferred from the model. |
| 21 | [General Staging Evaluation](https://www.cancer.gov/types/lung/hp/non-small-cell-lung-treatment-pdq#_471_toc) | — | Exclude | Staging workup and assessment of spread. |
| 22 | [General Staging Evaluation](https://www.cancer.gov/types/lung/hp/non-small-cell-lung-treatment-pdq#_471_toc) | — | Exclude | Staging workup and assessment of spread. |
| 23 | [General Staging Evaluation](https://www.cancer.gov/types/lung/hp/non-small-cell-lung-treatment-pdq#_471_toc) | — | Optional | Use only to distinguish a cancer type from a stage. |
| 24 | [General Staging Evaluation](https://www.cancer.gov/types/lung/hp/non-small-cell-lung-treatment-pdq#_471_toc) | — | Exclude | Staging procedures are outside the report. |
| 25 | [General Staging Evaluation](https://www.cancer.gov/types/lung/hp/non-small-cell-lung-treatment-pdq#_471_toc) | — | Optional | Examples of sampling methods, if requested. |
| 26 | [General Staging Evaluation](https://www.cancer.gov/types/lung/hp/non-small-cell-lung-treatment-pdq#_471_toc) | — | Optional | Why pathological staging requires other evidence. |
| 27 | [General Staging Evaluation](https://www.cancer.gov/types/lung/hp/non-small-cell-lung-treatment-pdq#_471_toc) | — | Exclude | Treatment, prognosis and repeated sentences. Avoid presenting these after a model prediction. |
| 28 | [General Staging Evaluation](https://www.cancer.gov/types/lung/hp/non-small-cell-lung-treatment-pdq#_471_toc) | — | Exclude | Treatment, prognosis and repeated sentences. Avoid presenting these after a model prediction. |
| 29 | [General Staging Evaluation](https://www.cancer.gov/types/lung/hp/non-small-cell-lung-treatment-pdq#_471_toc) | — | Exclude | Treatment, prognosis and repeated sentences. Avoid presenting these after a model prediction. |
| 30 | [Molecular Features](https://www.cancer.gov/types/lung/hp/non-small-cell-lung-treatment-pdq#_484301_toc) | — | Exclude | Gene variants and drug response cannot be inferred. |
| 31 | [Molecular Features](https://www.cancer.gov/types/lung/hp/non-small-cell-lung-treatment-pdq#_484301_toc) | — | Exclude | Gene variants and drug response cannot be inferred. |
| 32 | [Screening tests have risks.](https://www.cancer.gov/types/lung/patient/lung-screening-pdq#_40) | — | Optional | General screening decisions and risks. |
| 33 | [False-negative test results can occur.](https://www.cancer.gov/types/lung/patient/lung-screening-pdq#_48) | Yes | Core | Explain missed findings as screening background. Does not define the model's Normal class. |
| 34 | [False-positive test results can occur.](https://www.cancer.gov/types/lung/patient/lung-screening-pdq#_45) | Yes | Core | Explain false alarms. Restrict the report to the relevant opening sentence. |
| 35 | [Chest x-rays and CT scans expose the chest to radiation.](https://www.cancer.gov/types/lung/patient/lung-screening-pdq#_54) | — | Exclude | Radiation, trials, screening intervals, smoking and survival are outside single-image interpretation. |
| 36 | [Tests are used to screen for different types of cancer when a person does not have symptoms.](https://www.cancer.gov/types/lung/patient/lung-screening-pdq#_15) | — | Exclude | Radiation, trials, screening intervals, smoking and survival are outside single-image interpretation. |
| 37 | [Screening with LDCT scans has been shown to decrease the risk of dying from lung cancer in heavy smokers.](https://www.cancer.gov/types/lung/patient/lung-screening-pdq#_28) | — | Exclude | Radiation, trials, screening intervals, smoking and survival are outside single-image interpretation. |
| 38 | [Screening with LDCT scans has been shown to decrease the risk of dying from lung cancer in heavy smokers.](https://www.cancer.gov/types/lung/patient/lung-screening-pdq#_28) | — | Exclude | Radiation, trials, screening intervals, smoking and survival are outside single-image interpretation. |
| 39 | [Screening with LDCT scans has been shown to decrease the risk of dying from lung cancer in heavy smokers.](https://www.cancer.gov/types/lung/patient/lung-screening-pdq#_28) | — | Exclude | Radiation, trials, screening intervals, smoking and survival are outside single-image interpretation. |
| 40 | [Screening with LDCT scans has been shown to decrease the risk of dying from lung cancer in heavy smokers.](https://www.cancer.gov/types/lung/patient/lung-screening-pdq#_28) | — | Exclude | Radiation, trials, screening intervals, smoking and survival are outside single-image interpretation. |
| 41 | [Screening with chest x-rays and/or sputum cytology does not decrease the risk of dying from lung cancer.](https://www.cancer.gov/types/lung/patient/lung-screening-pdq#_33) | — | Exclude | Radiation, trials, screening intervals, smoking and survival are outside single-image interpretation. |
| 42 | [Finding lung cancer may not improve health or help you live longer.](https://www.cancer.gov/types/lung/patient/lung-screening-pdq#_51) | — | Exclude | Radiation, trials, screening intervals, smoking and survival are outside single-image interpretation. |
| 43 | [Finding lung cancer may not improve health or help you live longer.](https://www.cancer.gov/types/lung/patient/lung-screening-pdq#_51) | — | Optional | Explain overdiagnosis separately from false alarms. |
| 44 | [Talk to your doctor about your risk for lung cancer and your need for screening tests.](https://www.cancer.gov/types/lung/patient/lung-screening-pdq#_75) | — | Optional | Screening decisions belong in a separate discussion. |
| 45 | [Definition of lung cancer](https://www.cancer.gov/types/lung/patient/non-small-cell-lung-treatment-pdq#_120) | — | Core | Plain-language definition of the cancer family. |
| 46 | [Non-small cell lung cancer is a type of cancer that forms in the tissues of the lung.](https://www.cancer.gov/types/lung/patient/non-small-cell-lung-treatment-pdq#_120) | — | Optional | Glossary for lung anatomy. Strip figure captions. |
| 47 | [Non-small cell lung cancer is a type of cancer that forms in the tissues of the lung.](https://www.cancer.gov/types/lung/patient/non-small-cell-lung-treatment-pdq#_120) | — | Optional | Explain air sacs in the adenocarcinoma definition. |
| 48 | [Non-small cell lung cancer is a type of cancer that forms in the tissues of the lung.](https://www.cancer.gov/types/lung/patient/non-small-cell-lung-treatment-pdq#_120) | — | Exclude | Pleural anatomy adds little to the four labels. |
| 49 | [Non-small cell lung cancer is a type of cancer that forms in the tissues of the lung.](https://www.cancer.gov/types/lung/patient/non-small-cell-lung-treatment-pdq#_120) | — | Core | Explain that small cell lung cancer is outside the available labels. |
| 50 | [There are several types of non-small cell lung cancer.](https://www.cancer.gov/types/lung/patient/non-small-cell-lung-treatment-pdq#_124) | Yes | Core | Squamous cell definition. Keep the defining sentence. |
| 51 | [There are several types of non-small cell lung cancer.](https://www.cancer.gov/types/lung/patient/non-small-cell-lung-treatment-pdq#_124) | Yes | Core | Large cell definition. Preserve the uncertainty in the source wording. |
| 52 | [There are several types of non-small cell lung cancer.](https://www.cancer.gov/types/lung/patient/non-small-cell-lung-treatment-pdq#_124) | Yes | Core | Adenocarcinoma definition. Explain air sacs in plain English. |
| 53 | [There are several types of non-small cell lung cancer.](https://www.cancer.gov/types/lung/patient/non-small-cell-lung-treatment-pdq#_124) | — | Optional | Examples showing other subtypes exist. Avoid suggesting a fifth prediction. |
| 54 | [Signs and symptoms of non-small cell lung cancer include coughing and shortness of breath.](https://www.cancer.gov/types/lung/patient/non-small-cell-lung-treatment-pdq#_267) | — | Exclude | Repeated symptom introduction and symptom checklists. |
| 55 | [Signs and symptoms of non-small cell lung cancer include coughing and shortness of breath.](https://www.cancer.gov/types/lung/patient/non-small-cell-lung-treatment-pdq#_267) | — | Exclude | Repeated symptom introduction and symptom checklists. |
| 56 | [Signs and symptoms of non-small cell lung cancer include coughing and shortness of breath.](https://www.cancer.gov/types/lung/patient/non-small-cell-lung-treatment-pdq#_267) | — | Exclude | Repeated symptom introduction and symptom checklists. |
| 57 | [Tests that examine the lungs are used to diagnose and stage non-small cell lung cancer.](https://www.cancer.gov/types/lung/patient/non-small-cell-lung-treatment-pdq#_271) | — | Optional | Separate diagnosis from staging. Omit surgery and treatment planning. |
| 58 | [Tests that examine the lungs are used to diagnose and stage non-small cell lung cancer.](https://www.cancer.gov/types/lung/patient/non-small-cell-lung-treatment-pdq#_271) | — | Optional | General laboratory context only. |
| 59 | [Tests that examine the lungs are used to diagnose and stage non-small cell lung cancer.](https://www.cancer.gov/types/lung/patient/non-small-cell-lung-treatment-pdq#_271) | — | Exclude | Chest X-ray description does not explain the CT result. |
| 60 | [Tests that examine the lungs are used to diagnose and stage non-small cell lung cancer.](https://www.cancer.gov/types/lung/patient/non-small-cell-lung-treatment-pdq#_271) | — | Core | Explain how one slice differs from a CT series. Omit unrelated regions. |
| 61 | [If lung cancer is suspected, you will have a biopsy.](https://www.cancer.gov/types/lung/patient/non-small-cell-lung-treatment-pdq#_477) | — | Core | Sample review by a pathologist. Select one sentence and remove procedural detail. |
| 62 | [If lung cancer is suspected, you will have a biopsy.](https://www.cancer.gov/types/lung/patient/non-small-cell-lung-treatment-pdq#_477) | Yes | Core | Current tissue examination sentence. Split the mixed biopsy and ultrasound text. |
| 63 | [If lung cancer is suspected, you will have a biopsy.](https://www.cancer.gov/types/lung/patient/non-small-cell-lung-treatment-pdq#_477) | — | Optional | Sampling procedures for a glossary. Remove repeated figure descriptions. |
| 64 | [If lung cancer is suspected, you will have a biopsy.](https://www.cancer.gov/types/lung/patient/non-small-cell-lung-treatment-pdq#_477) | — | Optional | Sampling procedures for a glossary. Remove repeated figure descriptions. |
| 65 | [If lung cancer is suspected, you will have a biopsy.](https://www.cancer.gov/types/lung/patient/non-small-cell-lung-treatment-pdq#_477) | — | Exclude | Detailed invasive procedures are unnecessary for label explanation. |
| 66 | [If lung cancer is suspected, you will have a biopsy.](https://www.cancer.gov/types/lung/patient/non-small-cell-lung-treatment-pdq#_477) | — | Exclude | Detailed invasive procedures are unnecessary for label explanation. |
| 67 | [If lung cancer is suspected, you will have a biopsy.](https://www.cancer.gov/types/lung/patient/non-small-cell-lung-treatment-pdq#_477) | — | Exclude | Detailed invasive procedures are unnecessary for label explanation. |
| 68 | [If lung cancer is suspected, you will have a biopsy.](https://www.cancer.gov/types/lung/patient/non-small-cell-lung-treatment-pdq#_477) | — | Exclude | Detailed invasive procedures are unnecessary for label explanation. |
| 69 | [If lung cancer is suspected, you will have a biopsy.](https://www.cancer.gov/types/lung/patient/non-small-cell-lung-treatment-pdq#_477) | — | Optional | Tissue review example. Avoid implying lymph node involvement. |
| 70 | [If lung cancer is suspected, you will have a biopsy.](https://www.cancer.gov/types/lung/patient/non-small-cell-lung-treatment-pdq#_477) | — | Optional | Plain-language explanation of molecular markers if discussing NICE. |
| 71 | [If lung cancer is suspected, you will have a biopsy.](https://www.cancer.gov/types/lung/patient/non-small-cell-lung-treatment-pdq#_477) | — | Core | Why tissue testing can help distinguish cancer types. Omit technical staining details. |
| 72 | [After non-small cell lung cancer has been diagnosed, tests are done to find out if cancer cells have spread within the chest or to other parts of the body.](https://www.cancer.gov/types/lung/patient/non-small-cell-lung-treatment-pdq#_136) | — | Optional | Define staging only to explain the limits of the app. |
| 73 | [After non-small cell lung cancer has been diagnosed, tests are done to find out if cancer cells have spread within the chest or to other parts of the body.](https://www.cancer.gov/types/lung/patient/non-small-cell-lung-treatment-pdq#_136) | — | Exclude | Other imaging, lung function and bone marrow tests. |
| 74 | [After non-small cell lung cancer has been diagnosed, tests are done to find out if cancer cells have spread within the chest or to other parts of the body.](https://www.cancer.gov/types/lung/patient/non-small-cell-lung-treatment-pdq#_136) | — | Exclude | Other imaging, lung function and bone marrow tests. |
| 75 | [After non-small cell lung cancer has been diagnosed, tests are done to find out if cancer cells have spread within the chest or to other parts of the body.](https://www.cancer.gov/types/lung/patient/non-small-cell-lung-treatment-pdq#_136) | — | Exclude | Other imaging, lung function and bone marrow tests. |
| 76 | [After non-small cell lung cancer has been diagnosed, tests are done to find out if cancer cells have spread within the chest or to other parts of the body.](https://www.cancer.gov/types/lung/patient/non-small-cell-lung-treatment-pdq#_136) | — | Exclude | Other imaging, lung function and bone marrow tests. |
| 77 | [After non-small cell lung cancer has been diagnosed, tests are done to find out if cancer cells have spread within the chest or to other parts of the body.](https://www.cancer.gov/types/lung/patient/non-small-cell-lung-treatment-pdq#_136) | — | Exclude | Other imaging, lung function and bone marrow tests. |
| 78 | [Some people decide to get a second opinion.](https://www.cancer.gov/types/lung/patient/non-small-cell-lung-treatment-pdq#_641) | — | Optional | Second opinion context only. Avoid assuming an established diagnosis. |
| 79 | [Some people decide to get a second opinion.](https://www.cancer.gov/types/lung/patient/non-small-cell-lung-treatment-pdq#_641) | — | Exclude | Service directory and external navigation. |
| 80 | [Certain factors affect the prognosis (chance of recovery) and treatment options.](https://www.cancer.gov/types/lung/patient/non-small-cell-lung-treatment-pdq#_128) | — | Exclude | Prognosis, treatment selection and trials are outside the model's output. |
| 81 | [Certain factors affect the prognosis (chance of recovery) and treatment options.](https://www.cancer.gov/types/lung/patient/non-small-cell-lung-treatment-pdq#_128) | — | Exclude | Prognosis, treatment selection and trials are outside the model's output. |
| 82 | [Certain factors affect the prognosis (chance of recovery) and treatment options.](https://www.cancer.gov/types/lung/patient/non-small-cell-lung-treatment-pdq#_128) | — | Exclude | Prognosis, treatment selection and trials are outside the model's output. |
| 83 | [Certain factors affect the prognosis (chance of recovery) and treatment options.](https://www.cancer.gov/types/lung/patient/non-small-cell-lung-treatment-pdq#_128) | — | Exclude | Prognosis, treatment selection and trials are outside the model's output. |
| 84 | [Patient Population Under Consideration](https://www.uspreventiveservicestaskforce.org/uspstf/recommendation/lung-cancer-screening#Practice%20Considerations) | — | Exclude | Screening population, risks, timing, treatment, uptake and cessation policies need separate context. |
| 85 | [Assessment of Risk](https://www.uspreventiveservicestaskforce.org/uspstf/recommendation/lung-cancer-screening#Practice%20Considerations) | — | Exclude | Screening population, risks, timing, treatment, uptake and cessation policies need separate context. |
| 86 | [Assessment of Risk](https://www.uspreventiveservicestaskforce.org/uspstf/recommendation/lung-cancer-screening#Practice%20Considerations) | — | Exclude | Screening population, risks, timing, treatment, uptake and cessation policies need separate context. |
| 87 | [Assessment of Risk](https://www.uspreventiveservicestaskforce.org/uspstf/recommendation/lung-cancer-screening#Practice%20Considerations) | — | Exclude | Screening population, risks, timing, treatment, uptake and cessation policies need separate context. |
| 88 | [Screening Tests](https://www.uspreventiveservicestaskforce.org/uspstf/recommendation/lung-cancer-screening#Practice%20Considerations) | — | Exclude | Screening population, risks, timing, treatment, uptake and cessation policies need separate context. |
| 89 | [Screening Intervals](https://www.uspreventiveservicestaskforce.org/uspstf/recommendation/lung-cancer-screening#Practice%20Considerations) | — | Exclude | Screening population, risks, timing, treatment, uptake and cessation policies need separate context. |
| 90 | [Treatment and Interventions](https://www.uspreventiveservicestaskforce.org/uspstf/recommendation/lung-cancer-screening#Practice%20Considerations) | — | Exclude | Screening population, risks, timing, treatment, uptake and cessation policies need separate context. |
| 91 | [Implementation of Lung Cancer Screening](https://www.uspreventiveservicestaskforce.org/uspstf/recommendation/lung-cancer-screening#Practice%20Considerations) | — | Exclude | Screening population, risks, timing, treatment, uptake and cessation policies need separate context. |
| 92 | [Screening Eligibility, Screening Intervals, and Starting and Stopping Ages](https://www.uspreventiveservicestaskforce.org/uspstf/recommendation/lung-cancer-screening#Practice%20Considerations) | — | Exclude | Screening population, risks, timing, treatment, uptake and cessation policies need separate context. |
| 93 | [Screening Eligibility, Screening Intervals, and Starting and Stopping Ages](https://www.uspreventiveservicestaskforce.org/uspstf/recommendation/lung-cancer-screening#Practice%20Considerations) | — | Exclude | Screening population, risks, timing, treatment, uptake and cessation policies need separate context. |
| 94 | [Smoking Cessation Counseling](https://www.uspreventiveservicestaskforce.org/uspstf/recommendation/lung-cancer-screening#Practice%20Considerations) | — | Exclude | Screening population, risks, timing, treatment, uptake and cessation policies need separate context. |
| 95 | [Shared Decision-Making](https://www.uspreventiveservicestaskforce.org/uspstf/recommendation/lung-cancer-screening#Practice%20Considerations) | — | Optional | Guideline context for screening limitations and shared decisions only. |
| 96 | [Standardization of LDCT Screening and Follow-up of Abnormal Findings](https://www.uspreventiveservicestaskforce.org/uspstf/recommendation/lung-cancer-screening#Practice%20Considerations) | — | Optional | Screening trial expertise and generalizability. Do not transfer trial performance to the model. |
| 97 | [Standardization of LDCT Screening and Follow-up of Abnormal Findings](https://www.uspreventiveservicestaskforce.org/uspstf/recommendation/lung-cancer-screening#Practice%20Considerations) | — | Optional | Explain the difference between Lung-RADS and the four dataset labels. Never assign Lung-RADS here. |
| 98 | [Additional Tools and Resources](https://www.uspreventiveservicestaskforce.org/uspstf/recommendation/lung-cancer-screening#Practice%20Considerations) | — | Exclude | Resource links and prevention advice unrelated to the prediction. |
| 99 | [Additional Tools and Resources](https://www.uspreventiveservicestaskforce.org/uspstf/recommendation/lung-cancer-screening#Practice%20Considerations) | — | Exclude | Resource links and prevention advice unrelated to the prediction. |
| 100 | [Other Related USPSTF Recommendations](https://www.uspreventiveservicestaskforce.org/uspstf/recommendation/lung-cancer-screening#Practice%20Considerations) | — | Exclude | Resource links and prevention advice unrelated to the prediction. |

Corpus SHA-256 `36407d220ff7da6af79f5605eae43fa6c5e718ab93e1c417b27a5e324dbcefc6`
