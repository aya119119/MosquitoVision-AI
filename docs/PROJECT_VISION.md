> **Audit notes (2026-11-27). The text below is the author's vision, kept verbatim. These are verified factual corrections; evidence is in `docs/DATASETS.md` and `reports/dataset_audit/`.**
> 1. Dataset B link: `https://zenodo.org/records/10522893` redirects to an unrelated record (a nanoparticle paper). The AI Mosquito Alert Challenge Dataset 2023 is **Zenodo 15063886 (DOI 10.5281/zenodo.15063886)**. It has 10,357 images, one bounding box per image, and these classes: albopictus 4,612, culex 4,563, culiseta 622, japonicus-koreicus 429, **anopheles 84**, aegypti 47. Licence: CC BY-NC-SA 4.0.
> 2. Dataset A (Zenodo 14238701) has 3,000 files but only **1,081 unique files** and about **645 independent photos** once verified mirrored, rotated or zoomed copies are merged (geometric verification, 2026-11-28). Culex has 40 unique files, 20 independent photos. See `reports/dataset_audit/v1_baseline/V1_BASELINE_AUDIT.md`.
> 3. Dataset C: the archive (BioImage Archive S-BIAD1478, CC BY 4.0) has grown beyond the paper's 18,104 images. It also ships **741 wing segmentation masks** and per-image specimen, sex, device and country metadata.
> 4. NASA POWER meteorology is natively 0.5° × 0.625°, and solar data 1° × 1°. Grids finer than that repeat identical climate values, so `config.yaml` sets `grid.cell_deg: 0.5`.
> 5. GBIF: the v1 species-match API is deprecated (use v2 with a pinned `checklistKey`). About 41% of Morocco's mosquito "presence" records are region-level expert statuses (ECDC VectorDistributionStatus) placed at polygon centres. These are kept separate from point records.
> 6. The existing CNN is kept, frozen, as **Visual AI Baseline V1** (`exp2_improved`). It is the comparison point for every V2 experiment.

# MosquitoVision AI
## An Integrated Visual and Environmental Intelligence Platform for Predictive Mosquito Surveillance

### 1. Project Overview

MosquitoVision AI is an AI-powered environmental surveillance platform designed to improve how mosquito populations are observed, analysed, and monitored. The project combines advanced computer vision, deep learning, environmental data analysis, geospatial intelligence, and predictive machine learning to transform mosquito observations and environmental information into actionable surveillance insights.

Rather than functioning as a conventional image-classification application, MosquitoVision AI aims to develop an integrated intelligence system capable of analysing mosquito photographs, extracting biological and morphological information, evaluating the reliability of visual predictions, understanding environmental conditions associated with mosquito occurrence, and estimating which geographical areas may be more suitable for mosquito activity in future periods.

The platform is organised around four interconnected intelligence components:

1. **Visual Intelligence:** Detects mosquitoes in photographs, analyses their morphological characteristics, identifies their taxonomic groups, and evaluates the reliability of the visual results.
2. **Environmental Intelligence:** Collects, processes, and analyses environmental and climatic variables associated with mosquito occurrence.
3. **Predictive Intelligence:** Combines historical occurrence information and environmental indicators to estimate future mosquito occurrence likelihood and identify potentially higher-priority surveillance areas.
4. **Geospatial and Decision-Support Intelligence:** Presents visual observations, environmental indicators, predictions, and uncertainty through geographical maps and an interactive monitoring interface.

The central objective is to move beyond identifying individual mosquitoes and develop a system that helps answer broader questions:

- What mosquito group is visible in an observation?
- What biological and morphological evidence can be extracted from the photograph?
- How reliable is the identification?
- What environmental conditions are associated with mosquito occurrence?
- Where are mosquitoes more likely to occur under particular environmental conditions?
- Which geographical areas should receive greater surveillance attention?

The system is intended to support research, environmental monitoring, and public-health surveillance. Its predictions concern mosquito occurrence or environmental suitability, not confirmed mosquito presence, disease diagnosis, or direct prediction of disease outbreaks.

---

# 2. System Architecture

MosquitoVision AI consists of four main layers.

| Layer | Responsibility | Main technologies |
|---|---|---|
| Visual Intelligence | Detection, morphology analysis, taxonomic identification, uncertainty assessment | PyTorch, YOLOv8, U-Net, ConvNeXt-Tiny |
| Environmental Intelligence | Environmental data collection, processing, feature engineering, and analysis | GBIF, NASA POWER, Pandas, GeoPandas |
| Predictive Intelligence | Estimate mosquito occurrence likelihood and environmental suitability | XGBoost, Random Forest, scikit-learn |
| Geospatial and Decision Support | Display observations, environmental conditions, predictions, and surveillance priorities | Next.js, React, TypeScript, Tailwind CSS, FastAPI, Folium/Plotly visual outputs |

Each layer has a specific responsibility but contributes to a shared surveillance workflow.

# 3. Visual Intelligence Engine

## 3.1 Objective

The Visual Intelligence Engine is the first and most developed component of MosquitoVision AI.

Its objective is to transform ordinary mosquito photographs into structured visual observations containing information about the detected specimen, its visible morphological characteristics, its predicted taxonomic group, and the reliability of the model's conclusions.

The system will not be limited to assigning an image to one of three categories. It will investigate several computer-vision tasks:

- Mosquito object detection.
- Specimen segmentation.
- Morphological feature extraction.
- Fine-grained taxonomic identification.
- Image-quality assessment.
- Prediction uncertainty estimation.

This creates a multi-task computer-vision pipeline in which different models and learning components contribute to the analysis of the same specimen.

## 3.2 Visual AI Architecture

### Module 1 — Mosquito Object Detection

**Technology: YOLOv8**

The first module will locate mosquitoes within photographs and identify their positions using bounding boxes.

Instead of requiring every photograph to contain a perfectly cropped mosquito, the detection system will learn to identify mosquito specimens in more realistic images.

Its responsibilities include:

- Detecting mosquitoes within larger photographs.
- Locating individual specimens using bounding boxes.
- Supporting images containing multiple insects, where the training data permits.
- Producing confidence scores for detected objects.
- Extracting individual mosquito crops for subsequent analysis.

**Output:**
- Detected mosquito locations.
- Bounding-box coordinates.
- Detection confidence.
- Cropped specimen images.

**Why YOLOv8?**

YOLOv8 provides a practical object-detection baseline with bounding-box predictions. It allows the project to move beyond whole-image classification and investigate whether mosquito detection can work under more realistic image conditions.

The selected implementation and version will be fixed during the experimental setup to ensure reproducibility.

### Module 2 — Specimen Segmentation

**Technology: U-Net**

After detection, the next objective is to separate the mosquito specimen from the surrounding background.

Segmentation operates at the pixel level and produces a mask identifying which pixels belong to the mosquito.

This is useful because photographs may contain complex backgrounds, shadows, surfaces, and other objects that interfere with morphological analysis.

The segmentation module will:

- Isolate the mosquito from its background.
- Produce pixel-level specimen masks.
- Reduce background interference during feature extraction.
- Allow subsequent experiments to compare analysis on original images and segmented specimens.

**Output:**
- Segmentation masks.
- Isolated mosquito images.
- Segmented regions for subsequent analysis.

**Why U-Net?**

U-Net is an established encoder-decoder architecture designed for image segmentation. Its ability to combine contextual information with spatial details makes it a suitable starting point for isolating small biological specimens.

**Annotation requirement:** The available bounding-box dataset does not automatically provide pixel-level masks. Initial masks can be generated using SAM 2, a promptable segmentation model, and then manually inspected and corrected. A validated subset will be used to train and evaluate U-Net.

SAM 2 is therefore an annotation-support tool, not evidence that a fully supervised segmentation dataset already exists.

### Module 3 — Morphological Feature Extraction

**Technology: ConvNeXt-Tiny with Multi-Scale Feature Fusion**

This module is the central deep-learning component of the visual intelligence engine.

Its objective is to learn visual representations of mosquito morphology, including information associated with:

- Body shape and structure.
- Wing patterns and venation.
- Leg markings.
- Thorax and abdomen appearance.
- Distinctive visible markings.
- Other taxonomically relevant visual characteristics.

The selected backbone is **ConvNeXt-Tiny**, initialized with pretrained ImageNet weights and fine-tuned on the mosquito datasets.

ConvNeXt-Tiny is a modern convolutional neural network that uses design ideas inspired by developments in contemporary computer vision. It offers a stronger experimental starting point than relying exclusively on classic architectures such as LeNet, AlexNet, or VGGNet.

**Why ConvNeXt-Tiny?**

- It provides hierarchical visual representations.
- It can capture different levels of image information.
- It is suitable for transfer learning when labelled domain-specific datasets are limited.
- It offers a manageable starting point for experimentation compared with larger backbones.
- Its intermediate feature maps can be used for multi-scale feature fusion.

#### Proposed Multi-Scale Feature Fusion

A key research experiment will investigate whether combining features from different ConvNeXt stages improves the representation of fine-grained mosquito morphology.

The motivation is that mosquito identification may depend on both:

- Larger structural characteristics, such as overall body shape.
- Smaller visual characteristics, such as wing patterns and leg markings.

The proposed module will combine intermediate feature maps at different spatial resolutions using projection layers, spatial alignment, and feature-fusion operations.

The resulting representation will be passed to the task-specific prediction heads.

**Research hypothesis:** Combining fine and coarse visual representations may improve fine-grained mosquito recognition compared with using the standard ConvNeXt-Tiny classification output alone.

This is a hypothesis to evaluate experimentally, not an established improvement.

**Output:**
- Learned morphological feature representations.
- Multi-scale feature embeddings.
- Visual features for identification and downstream analysis.

A dedicated wing dataset will also be used to investigate fine-grained wing morphology. Since wing microscopy images are different from ordinary whole-body photographs, this will be treated as a separate domain-specific experiment rather than assuming the two image types are interchangeable.

### Module 4 — Multi-Task Taxonomic Identification

**Technology: Shared ConvNeXt backbone with task-specific classification heads**

Instead of using a single classification output, the project will investigate a multi-task learning architecture.

A shared feature extractor will learn general visual representations, while separate prediction heads will perform different related tasks.

The proposed heads are:

**A. Taxonomic Identification Head**

Predicts the mosquito group using available taxonomic labels.

The initial target groups are:

- Aedes
- Anopheles
- Culex

Where the annotations support more detailed identification, the model can investigate species-level predictions.

A hierarchical prediction structure will distinguish between genus-level and species-level identification. The system must not claim species-level certainty when the available image or training labels only support genus-level identification.

**B. Morphological Attribute Head**

Learns to predict annotated visual characteristics, such as:

- Presence of visible wing markings.
- Leg-marking characteristics.
- Selected body-pattern characteristics.
- Other predefined morphological attributes.

These attributes require suitable labels. They cannot simply be inferred from the existence of a taxonomic class label.

**C. Optional Image-Quality Head**

Predicts whether an image is sufficiently clear for the intended visual tasks.

It can be trained using quality labels or carefully defined quality categories.

The initial quality categories may include:

- Suitable for analysis.
- Partially suitable.
- Insufficient visual evidence.

This module will investigate how image quality affects the reliability of identification.

### Module 5 — Uncertainty and Reliability Assessment

**Technologies: Temperature Scaling, Monte Carlo Dropout, and scikit-learn**

A major objective of the visual engine is to avoid presenting every prediction as equally reliable.

A mosquito image may be blurred, poorly illuminated, partially visible, or captured from an angle that hides important morphological characteristics.

The reliability module will therefore investigate whether the model can identify situations in which its prediction should be treated cautiously.

The initial implementation will include:

1. Image-quality assessment using measurable characteristics such as blur, brightness, contrast, and visibility.
2. Prediction-probability calibration using temperature scaling.
3. Evaluation of calibration using reliability diagrams, Expected Calibration Error, and Brier score.
4. An uncertainty-based review mechanism that can flag predictions requiring additional inspection.

Monte Carlo Dropout or a small ensemble of models can be investigated as additional uncertainty-estimation approaches.

**Output:**
- Calibrated prediction probabilities.
- Image-quality status.
- Uncertainty indicators.
- A recommendation to request a clearer image or expert review when appropriate.

The model's confidence score must not be treated as proof that a prediction is correct. Calibration and external validation are necessary.

### Module 6 — Visual Explanation and Interpretation

**Technology: Grad-CAM**

To improve interpretability, Grad-CAM will be used to visualise image regions that influence the CNN's predictions.

This can help investigate whether the model relies on biologically meaningful regions, such as wings or body markings, or whether it is relying on irrelevant background patterns.

Grad-CAM is an explanatory visualisation technique, not proof of biological reasoning.

**Output:**
- Heatmaps of influential image regions.
- Visual comparison between model attention and annotated morphological regions.
- Supporting material for error analysis and research reporting.

## 3.3 Visual Intelligence Output

The complete visual engine will produce a structured observation containing:

- Image identifier.
- Detection results.
- Bounding-box coordinates.
- Segmentation mask, where available.
- Extracted visual representations.
- Predicted taxonomic group.
- Morphological attribute predictions, where supported.
- Calibrated confidence.
- Image-quality assessment.
- Uncertainty and expert-review flags.
- Optional Grad-CAM visualisation.

This output will become the visual component of the wider surveillance platform.

## 3.4 Visual AI Datasets

The visual engine will use three complementary datasets.

### Dataset A — Existing 3,000-image mosquito dataset

**Source:** Zenodo record 14238701.

This is the existing dataset containing approximately 3,000 images across three groups:

- Aedes
- Anopheles
- Culex

**Purpose:**

- Establish the initial classification baseline.
- Fine-tune and evaluate taxonomic identification.
- Compare the existing CNN approach with ConvNeXt-Tiny.
- Investigate the effect of multi-scale features.
- Test multi-task learning where suitable additional annotations are available.

The dataset will be audited before use to verify its exact class distribution, image sources, duplicates, image dimensions, label reliability, and license.

Its existing class labels do not automatically provide detection boxes, segmentation masks, or morphological attribute labels.

### Dataset B — AI Mosquito Alert Challenge 2023

**Source:** Zenodo record 15063886, DOI 10.5281/zenodo.15063886. Record 10522893 is unrelated.

The dataset contains 10,357 labelled images with one bounding-box annotation per image and multiple taxonomic categories. Verified counts and class imbalance are documented in `docs/DATASETS.md`.

**Purpose:**

- Train the YOLOv8 detection module.
- Evaluate detection under more realistic photographic conditions.
- Investigate the use of compatible taxonomic labels for identification.
- Evaluate performance on images from a different dataset source.
- Examine robustness to variations in backgrounds and image quality.

The annotations include bounding boxes, not full pixel-level masks.

The taxonomy must be harmonised with the existing dataset before combining labels. For example, a broad Anopheles category cannot be treated as equivalent to a particular Anopheles species.

**License:** CC BY-NC-SA 4.0. The archive's `license.txt` is stricter than its Zenodo metadata field. Derived data and weights trained on this dataset remain non-commercial and share-alike; credit the Mosquito Alert Community.

### Dataset C — Comprehensive Mosquito Wing Image Repository (2025)

**Source:** Scientific Data publication and associated dataset.

The paper reports:

- 18,104 wing images.
- 10,500 specimens.
- Nine mosquito genera.

The current BioImage Archive release contains 28,122 Culicidae rows and 741 wing segmentation masks. These are wing masks, not whole-mosquito segmentation masks. The measured selection manifest and file sizes remain pending.

**Purpose:**

- Investigate fine-grained wing morphology.
- Learn visual representations of wing patterns and venation.
- Evaluate whether wing-specific features can improve taxonomic discrimination.
- Conduct a dedicated morphology experiment.
- Explore transfer of learned wing representations to compatible identification tasks.

The wing images are a different visual domain from ordinary whole-body photographs. Their use will therefore be separated from whole-body detection and classification experiments.

**License:** CC BY 4.0 for the archive dataset. The authors' classifier code repositories have no identified license; do not reuse that code.

### Dataset Integration Strategy

The three datasets will not be blindly merged.

Each will have a dedicated preprocessing and annotation pipeline.

| Dataset | Main task | Annotation type |
|---|---|---|
| Existing 3,000 images | Whole-image identification | Taxonomic class labels |
| Mosquito Alert Challenge | Object detection and compatible identification | Bounding boxes and taxonomic labels |
| Wing Image Repository | Wing morphology | Wing images and specimen/taxonomic metadata |

Before combining data, the project will perform:

- Duplicate detection.
- Image-source tracking.
- Taxonomic label harmonisation.
- License verification.
- Annotation validation.
- Specimen-level data splitting where possible.
- Separate evaluation for different image domains.

This will help prevent data leakage and ensure that reported performance represents actual generalisation.

---

# 4. Environmental Intelligence Engine

## 4.1 Objective

The Environmental Intelligence Engine will analyse environmental conditions associated with mosquito occurrence.

Mosquito populations are influenced by multiple environmental factors, including temperature, precipitation, humidity, seasonal changes, and geographical conditions.

The objective is to combine historical mosquito occurrence records with environmental information to understand which conditions are associated with mosquito observations.

This component moves MosquitoVision AI beyond image analysis and toward environmental surveillance.

## 4.2 Environmental Data Sources

### Dataset D — GBIF Occurrence Records

**Source:** https://www.gbif.org/

GBIF (Global Biodiversity Information Facility) provides biodiversity occurrence records from research institutions, scientific collections, citizen-science initiatives, and other data contributors.

For MosquitoVision AI, GBIF will provide historical mosquito occurrence records.

The collection will focus on the selected mosquito taxa, initially including:

- Aedes
- Anopheles
- Culex

Records will be filtered according to:

- Taxonomic validity.
- Geographic coordinates.
- Observation date.
- Duplicate records.
- Coordinate uncertainty.
- Relevant data-quality flags.
- Available observation metadata.

The resulting dataset will contain geographically and temporally referenced mosquito observations.

**Why GBIF?**

It provides a source of historical occurrence information that can be connected to environmental conditions.

However, GBIF is not a systematic mosquito surveillance network. Its records may be unevenly distributed across regions and time. The absence of an occurrence record does not prove that mosquitoes were absent.

The project must account for sampling bias and observation effort when preparing training data.

### Dataset E — NASA POWER Climate Data

**Source:** https://power.larc.nasa.gov/

NASA POWER provides meteorological and solar-related environmental information.

The project will use it to retrieve historical environmental variables corresponding to the dates and geographical locations of mosquito occurrence records.

Initial variables will include:

- Air temperature.
- Minimum and maximum temperature, where available.
- Precipitation.
- Relative humidity, where available.
- Wind speed.
- Solar radiation.

The exact variable names, temporal resolution, units, and availability will be documented when the data are downloaded.

**Why NASA POWER?**

It provides accessible historical environmental information that can be linked to geographic occurrence records. It is a practical starting point for constructing a climate-feature dataset without needing to build a complex climate-data infrastructure.

### Additional Environmental Sources

The project may incorporate additional datasets after the initial environmental pipeline is working.

**ERA5-Land**

Source: https://cds.climate.copernicus.eu/

Potential use:

- Higher-resolution land-surface and meteorological information.
- Temperature and precipitation analysis.
- Soil-moisture and other environmental indicators.

**WorldClim**

Source: https://www.worldclim.org/

Potential use:

- Long-term climate surfaces.
- Bioclimatic variables.
- Regional environmental suitability analysis.

NASA POWER will be the initial climate source. ERA5-Land and WorldClim will be added only when they provide a clear scientific benefit.

## 4.3 Environmental Feature Engineering

The collected environmental variables will be transformed into model-ready features.

Potential features include:

**Climate features**
- Average temperature.
- Minimum and maximum temperature.
- Precipitation.
- Relative humidity.
- Wind speed.
- Solar radiation.

**Temporal features**
- Month.
- Season.
- Day of year.
- Historical temperature trends.
- Recent precipitation patterns.

**Lagged environmental features**
- Previous 7-day averages.
- Previous 14-day averages.
- Previous 30-day averages.
- Rolling precipitation totals.
- Changes in temperature and humidity over recent periods.

**Geographical features**
- Latitude.
- Longitude.
- Geographic region.
- Spatial grid or location identifier.

The use of lagged features will help investigate how environmental conditions preceding an observation relate to mosquito occurrence.

The final feature set will be selected according to data availability, scientific relevance, and validation results.

## 4.4 Environmental Analysis

Before building predictive models, the project will investigate relationships between mosquito observations and environmental conditions.

This analysis will include:

- Seasonal occurrence patterns.
- Geographical distribution.
- Temperature and precipitation relationships.
- Differences between mosquito groups.
- Environmental patterns associated with historical observations.
- Spatial and temporal data coverage.
- Potential sampling bias.

Visualisations and statistical analysis will help identify useful patterns and inform predictive feature selection.

---

# 5. Predictive Intelligence Engine

## 5.1 Objective

The Predictive Intelligence Engine is responsible for estimating where mosquito occurrence may be more likely under particular environmental conditions.

Its purpose is not to predict the exact number of mosquitoes in an area without suitable population data. Instead, the initial system will estimate relative occurrence likelihood or environmental suitability.

The engine will use historical mosquito occurrence information and associated environmental features.

## 5.2 Machine-Learning Models

### Model 1 — Random Forest

Random Forest will serve as an initial machine-learning baseline.

It will be used to:

- Establish a reference performance level.
- Investigate relationships between environmental variables and occurrence labels.
- Analyse feature importance.
- Provide a comparison against more advanced models.

### Model 2 — XGBoost

XGBoost will be the primary candidate for the initial environmental prediction model.

It is suitable for structured environmental data and can learn nonlinear relationships and interactions between variables.

Potential inputs include:

- Temperature.
- Precipitation.
- Humidity.
- Seasonal features.
- Geographical features.
- Historical occurrence information.
- Lagged environmental indicators.

**Output:**

An estimated occurrence-likelihood score or environmental-suitability score for a defined geographical and temporal unit.

XGBoost will be selected as the primary candidate only if it performs well under spatial and temporal validation.

### Model 3 — Temporal Deep Learning (Optional)

If sufficient continuous, consistently sampled time-series observations become available, the project may investigate an LSTM or another temporal neural-network architecture.

This model would examine sequences of environmental conditions and historical observations.

It will not be added simply to make the project more complex. The available data must justify its use.

## 5.3 Prediction Methodology

The initial predictive pipeline will follow these steps:

1. Collect mosquito occurrence records from GBIF.
2. Validate the records and extract their coordinates and dates.
3. Retrieve corresponding environmental variables from NASA POWER.
4. Match occurrence records with climate information.
5. Create a structured environmental dataset.
6. Define the geographical and temporal prediction units.
7. Develop appropriate occurrence and background or pseudo-absence samples.
8. Train Random Forest and XGBoost models.
9. Evaluate their ability to generalise across locations and time periods.
10. Generate occurrence-likelihood estimates for the selected study area.

### Important Scientific Considerations

GBIF occurrence data are presence records, not a complete record of where mosquitoes are absent.

Consequently:

- A missing occurrence record cannot automatically be labelled as a true absence.
- Background or pseudo-absence sampling must be designed carefully.
- Sampling effort and geographical coverage should be considered.
- Model evaluation should distinguish between true absence data and presence-background evaluation.
- Spatial autocorrelation and sampling bias must be addressed.
- The model must not claim to predict confirmed mosquito presence.

The initial target will therefore be framed as relative occurrence likelihood or environmental suitability, with limitations clearly reported.

## 5.4 Prediction Horizons

The project will distinguish between two types of predictions.

**A. Seasonal and longer-term environmental suitability**

Using historical environmental data, the model can investigate seasonal patterns and identify areas whose environmental conditions are associated with higher mosquito occurrence.

This is the most realistic first prediction target.

**B. Short-term occurrence forecasting**

A prediction for the next 7–14 days requires future weather information, such as forecasts from a suitable weather provider.

Historical NASA POWER and ERA5-Land observations alone cannot provide future weather forecasts.

Short-term forecasting will therefore be an extension that requires a separate forecast-data source and validation strategy.

---

# 6. Geospatial Intelligence and Decision-Support Platform

## 6.1 Objective

The Geospatial and Decision-Support layer will transform model outputs into an understandable monitoring interface.

It will connect visual observations, environmental indicators, and occurrence-likelihood estimates.

The objective is to make the results interpretable and useful to researchers and environmental surveillance teams.

## 6.2 Main Platform Features

### A. Visual Analysis Interface

Users will be able to submit mosquito photographs for analysis.

The interface will display:

- Detected mosquitoes.
- Bounding boxes.
- Segmentation masks, where available.
- Predicted taxonomic group.
- Morphological attributes, where supported.
- Calibrated confidence and uncertainty.
- Image-quality status.
- Grad-CAM visualisation.

### B. Environmental Monitoring Dashboard

This section will display:

- Historical temperature trends.
- Precipitation patterns.
- Humidity and other available environmental variables.
- Seasonal changes.
- Environmental relationships with historical mosquito observations.

### C. Predictive Surveillance Map

The platform will display geographical areas according to their estimated occurrence likelihood or environmental suitability.

The map may include:

- Historical mosquito occurrence records.
- Environmental suitability estimates.
- Areas requiring further observation.
- Geographical data coverage.
- Prediction uncertainty.
- Available surveillance observations.

### D. Model Interpretation

The interface will provide explanations of important environmental predictors, model limitations, and uncertainty.

Feature importance and other model-explanation methods will help users understand which variables influence the predictions.

The system will distinguish model estimates from verified field observations.

## 6.3 Proposed Technologies

- **Python:** Main programming language.
- **Next.js, React, TypeScript, and Tailwind CSS:** Local web dashboard, prepared for eventual Vercel frontend deployment.
- **FastAPI:** Separate Python inference and data API; it requires an independent Python deployment and persistent storage.
- **Folium and Plotly:** Optional map and research-visual generation within Python; no fabricated dashboard results.
- **GeoPandas:** Geospatial data processing.
- **Pandas and NumPy:** Data preparation and analysis.
- **PyTorch:** Visual deep-learning models.
- **scikit-learn:** Machine-learning models and evaluation.
- **XGBoost:** Environmental occurrence prediction.

The initial implementation will prioritise a functional research prototype before introducing a more complex deployment architecture.

---

# 7. Data Integration Between the Intelligence Engines

An important feature of MosquitoVision AI is the connection between visual observations and environmental prediction.

The Visual Intelligence Engine produces structured observations from photographs.

When reliable location and date metadata are available, these observations can contribute to the environmental surveillance dataset.

For example, an observation may contain:

- Observation identifier.
- Predicted mosquito group.
- Calibrated confidence.
- Image-quality status.
- Observation date.
- Geographic coordinates.
- Data-source information.
- Validation or expert-review status.

The environmental engine can then use suitable validated observations alongside historical occurrence records and climate data.

However, the existing 3,000-image dataset cannot automatically contribute to geographical prediction if it does not contain trustworthy location and date metadata.

Likewise, a model prediction from a photograph must not automatically be treated as a confirmed occurrence record.

The platform will distinguish:

1. **Historical occurrence records:** Records obtained from validated biodiversity or surveillance sources.
2. **AI-generated visual observations:** Predictions extracted from photographs.
3. **Expert-validated observations:** AI-generated or independently collected observations that have been reviewed.
4. **Environmental predictions:** Model estimates derived from environmental and historical occurrence information.

This separation is essential for maintaining scientific reliability.

---

# 8. Research Methodology and Experimental Design

The project will follow a modular experimental methodology.

## 8.1 Dataset Audit and Preparation

Before training, all datasets will be inspected.

The audit will include:

- Number of images.
- Class distribution.
- Image dimensions.
- Missing or incorrect labels.
- Duplicate images.
- Source and license information.
- Available annotations.
- Image-quality distribution.
- Taxonomic compatibility.

Dataset partitions will be designed to avoid data leakage.

Where possible, images of the same specimen and images from the same original source will be kept within the same data partition.

## 8.2 Visual AI Experiments

The visual component will be evaluated through the following experiments.

**E1 — Baseline classification**

Train and evaluate ConvNeXt-Tiny on the existing mosquito classification dataset.

Purpose: Establish the baseline performance of the modern CNN backbone.

**E2 — Object detection**

Train YOLOv8 using the Mosquito Alert bounding-box annotations.

Purpose: Evaluate mosquito localisation in real-world photographs.

**E3 — Segmentation**

Generate and validate a subset of segmentation masks, then train U-Net.

Purpose: Determine whether specimen isolation improves subsequent visual analysis.

**E4 — Multi-scale feature fusion**

Compare standard ConvNeXt-Tiny against ConvNeXt-Tiny with the proposed multi-scale feature-fusion module.

Purpose: Investigate whether combining fine and coarse visual representations improves identification and morphology-related performance.

**E5 — Multi-task learning**

Train the shared feature extractor with taxonomic and supported morphological prediction heads.

Purpose: Investigate whether related visual tasks can benefit from shared representations.

**E6 — Uncertainty and calibration**

Evaluate calibrated predictions and uncertainty-estimation methods.

Purpose: Determine whether the model can recognise when its predictions should be treated cautiously.

## 8.3 Environmental AI Experiments

The environmental component will compare:

- Environmental features alone.
- Environmental features with seasonal variables.
- Environmental features with historical occurrence information.
- Models with and without appropriate sampling-effort adjustments.

Random Forest and XGBoost will be evaluated using consistent data partitions.

## 8.4 Evaluation Metrics

### Object Detection

- Precision.
- Recall.
- mAP@50.
- mAP@50:95.

### Image Classification

- Accuracy.
- Balanced accuracy.
- Macro-F1.
- Per-class precision.
- Per-class recall.
- Confusion matrix.

### Segmentation

- Intersection over Union (IoU).
- Dice coefficient.
- Pixel-level precision and recall.

### Reliability

- Expected Calibration Error.
- Brier score.
- Reliability diagrams.
- Risk-versus-coverage analysis.

### Environmental Prediction

- Precision and recall where true absence labels exist.
- ROC-AUC and PR-AUC where their assumptions are appropriate.
- Brier score for probabilistic predictions.
- Spatial and temporal generalisation.
- Calibration.
- Sensitivity to background and pseudo-absence sampling.

The evaluation protocol will be adapted to the actual occurrence-data design. Presence-background modelling will not be presented as ordinary supervised presence-versus-absence classification.

## 8.5 Validation Strategy

The project will not rely exclusively on random train-test splitting.

For the visual component, evaluation will include source-aware and specimen-aware splits.

For the environmental component, validation will include:

- Spatial holdout.
- Temporal holdout.
- Geographic generalisation.
- Analysis of uneven observation coverage.

These experiments will help determine whether the system learns meaningful patterns rather than memorising dataset-specific characteristics.

---

# 9. Development Environment and Technical Stack

The project will primarily be developed in Python.

### Main Environment

- Google Colab for GPU-based training.
- Python 3.11 as the initial development target, subject to package compatibility.
- PyTorch for deep learning.
- CUDA-enabled GPU when available.
- GitHub for version control and collaboration.
- Jupyter notebooks for experimentation.

### Main Libraries

**Computer Vision**
- PyTorch.
- Torchvision.
- Ultralytics YOLO.
- OpenCV.
- Albumentations.
- Segmentation Models PyTorch, if useful for the U-Net implementation.
- SAM 2 for annotation assistance.

**Data Processing**
- NumPy.
- Pandas.
- SciPy.
- GeoPandas.
- Rasterio, where raster environmental data are used.

**Machine Learning**
- scikit-learn.
- XGBoost.
- TorchMetrics.

**Visualisation**
- Matplotlib.
- Seaborn.
- Plotly.
- Folium.
- Grad-CAM implementation compatible with PyTorch.

**Application**
- Next.js, React, TypeScript, and Tailwind CSS frontend.
- Separate FastAPI service calling Python inference modules.
- Local-first storage; production identity, persistent storage, security, and privacy review are prerequisites for public deployment.

Exact library versions will be recorded in a requirements file after the initial environment is tested.

---

# 10. Project Organisation

The proposed repository structure is:

```text
MosquitoVision-AI/
│
├── data/
│   ├── raw/
│   │   ├── existing_3000/
│   │   ├── mosquito_alert_2023/
│   │   ├── mosquito_wing_repository/
│   │   ├── gbif_occurrences/
│   │   └── climate/
│   │
│   ├── processed/
│   │   ├── detection/
│   │   ├── classification/
│   │   ├── segmentation/
│   │   ├── wing_morphology/
│   │   └── environmental/
│   │
│   └── splits/
│
├── notebooks/
│   ├── 01_dataset_audit.ipynb
│   ├── 02_detection_yolov8.ipynb
│   ├── 03_segmentation_masks.ipynb
│   ├── 04_convnext_baseline.ipynb
│   ├── 05_multiscale_features.ipynb
│   ├── 06_multitask_learning.ipynb
│   ├── 07_uncertainty_calibration.ipynb
│   ├── 08_visual_evaluation.ipynb
│   ├── 09_gbif_data_collection.ipynb
│   ├── 10_climate_data_collection.ipynb
│   ├── 11_environmental_analysis.ipynb
│   ├── 12_occurrence_prediction.ipynb
│   └── 13_integrated_evaluation.ipynb
│
├── models/
│   ├── detection/
│   ├── segmentation/
│   ├── vision/
│   ├── morphology/
│   └── environmental/
│
├── core/
│   └── mosquitovision/
│       ├── detection/
│       ├── segmentation/
│       ├── features/
│       ├── classification/
│       ├── morphology/
│       ├── uncertainty/
│       ├── observation/
│       ├── environmental/
│       ├── prediction/
│       └── geospatial/
│
├── app/
│   ├── dashboard.py
│   └── pages/
│       ├── visual_analysis.py
│       ├── environmental_monitoring.py
│       ├── predictive_surveillance.py
│       └── geographical_map.py
│
├── reports/
│   ├── dataset_audit/
│   ├── visual_evaluation/
│   ├── environmental_evaluation/
│   └── research_results/
│
├── tests/
│
├── config.yaml
├── requirements.txt
├── README.md
└── LICENSE
```

---

# 11. Expected Research Contributions

The research contribution of MosquitoVision AI will be investigated through several interconnected directions.

### Contribution 1 — Integrated Multi-Task Visual Intelligence

A visual pipeline combining detection, morphology-related feature learning, hierarchical identification, and reliability assessment.

The objective is to produce more informative visual observations than a conventional image classifier.

### Contribution 2 — Morphology-Aware Multi-Scale Feature Learning

An experimental feature-fusion module integrated into ConvNeXt-Tiny to investigate whether combining visual representations at different scales improves mosquito identification.

The contribution must be supported by controlled ablation studies against the standard backbone.

### Contribution 3 — Uncertainty-Aware Visual Observations

A reliability framework that investigates image quality, probability calibration, and uncertainty-based expert-review decisions.

The goal is to reduce overconfident predictions when visual evidence is insufficient.

### Contribution 4 — Integration of Visual and Environmental Information

A structured approach to connecting reliable mosquito observations with environmental and geographical information.

The goal is to investigate how visual observations can complement historical occurrence data in environmental surveillance.

### Contribution 5 — Environmental Occurrence Prediction

A predictive framework that uses historical mosquito occurrence records and climatic variables to estimate geographical occurrence likelihood and environmental suitability.

The contribution will include explicit consideration of sampling bias, spatial generalisation, and uncertainty.

These are proposed contributions, not claims that each technique is entirely new. A systematic literature review will be necessary to establish the exact research gap and novelty.

---

# 12. Real-World Impact and Applications

MosquitoVision AI is designed to support several practical applications.

**Environmental Surveillance**

Help monitoring teams organise mosquito observations and examine geographical and seasonal patterns.

**Public-Health Support**

Provide environmental and occurrence-related information that may help public-health teams decide where additional mosquito surveillance could be useful.

**Research and Entomology**

Provide visual analysis tools and structured observations that researchers can use to investigate mosquito morphology, identification, and environmental relationships.

**Geographical Monitoring**

Display areas with environmental conditions associated with higher mosquito occurrence likelihood, helping prioritise further field observations.

**Research Infrastructure**

Create a reusable platform that can incorporate additional mosquito datasets, environmental sources, and validated observations over time.

The platform will not replace field surveillance, laboratory identification, or expert entomological assessment. It will provide an additional source of information to support these activities.

---

# 13. Limitations and Scientific Considerations

Several limitations must be addressed throughout development.

1. **Limited initial image dataset:** The existing 3,000 images are useful for establishing a baseline but are insufficient to represent all real-world mosquito appearances and photographic conditions.

2. **Annotation availability:** Detection boxes, segmentation masks, and morphological attributes are different annotation types. They must be obtained or generated and validated separately.

3. **Taxonomic limitations:** Species-level identification will only be attempted where the dataset labels and visual evidence support it.

4. **Domain shift:** Microscopy images, phone photographs, and citizen-science images have different visual characteristics. Cross-domain generalisation must be evaluated.

5. **Environmental sampling bias:** Historical occurrence databases are unevenly sampled. The system must not confuse a lack of observations with a confirmed absence.

6. **Prediction uncertainty:** Environmental suitability does not establish that mosquitoes are physically present in a particular location.

7. **Forecast limitations:** Short-term predictions require future weather information. Historical climate observations alone are insufficient.

8. **Data licensing:** Each dataset's license must be reviewed independently. Non-commercial research data cannot automatically be used in a commercial product.

9. **Model reliability:** All model outputs must be evaluated using independent validation data and clearly communicated uncertainty.

---

# 14. Development Roadmap

The project will be developed progressively.

### Phase 1 — Dataset Audit and Research Foundation

- Verify the existing 3,000-image dataset.
- Download and inspect the Mosquito Alert dataset.
- Download and inspect the wing repository.
- Record data sources and licenses.
- Harmonise taxonomy where possible.
- Identify available annotations.
- Establish leakage-resistant data splits.

**Deliverable:** A documented and validated dataset inventory.

### Phase 2 — Visual Detection

- Prepare bounding-box annotations.
- Train YOLOv8.
- Evaluate detection performance.
- Analyse errors and difficult images.

**Deliverable:** A working mosquito-detection model.

### Phase 3 — Segmentation

- Generate initial masks using SAM 2.
- Validate and correct masks.
- Train U-Net on the validated subset.
- Compare original and segmented images.

**Deliverable:** A specimen-segmentation pipeline and evaluation report.

### Phase 4 — Advanced CNN and Morphology

- Fine-tune ConvNeXt-Tiny.
- Establish the classification baseline.
- Implement multi-scale feature fusion.
- Investigate the wing dataset separately.
- Develop morphology-related prediction heads where labels permit.
- Conduct ablation experiments.

**Deliverable:** A morphology-aware multi-task visual model.

### Phase 5 — Reliability and Explainability

- Assess image quality.
- Implement probability calibration.
- Investigate uncertainty-estimation methods.
- Integrate Grad-CAM.
- Evaluate expert-review flags.

**Deliverable:** An uncertainty-aware visual intelligence engine.

### Phase 6 — Environmental Data Collection

- Retrieve GBIF occurrence records.
- Clean and validate geographical and temporal metadata.
- Collect NASA POWER environmental variables.
- Match occurrence records with climate data.
- Explore seasonal and geographical patterns.

**Deliverable:** A structured environmental occurrence dataset.

### Phase 7 — Environmental Prediction

- Develop Random Forest baseline.
- Train XGBoost.
- Investigate background and pseudo-absence strategies.
- Evaluate spatial and temporal generalisation.
- Generate occurrence-likelihood estimates.

**Deliverable:** An environmental occurrence-prediction model.

### Phase 8 — Platform Integration

- Connect visual observations with the environmental data pipeline.
- Build the interactive dashboard.
- Add geographical maps and visualisations.
- Display model predictions and uncertainty.
- Test the complete workflow.

**Deliverable:** An integrated MosquitoVision AI research prototype.

### Phase 9 — Research Evaluation and Publication

- Consolidate experimental results.
- Perform ablation studies.
- Compare against appropriate baselines.
- Document limitations.
- Conduct the literature review.
- Prepare research figures, tables, and methodology.
- Develop the research paper.

**Deliverable:** A reproducible research project and a manuscript suitable for submission to an appropriate research venue, subject to the strength of the findings and novelty.

---

# 15. Final Project Vision

MosquitoVision AI aims to transform mosquito surveillance from isolated visual identification into an integrated, data-driven environmental intelligence process.

By combining multi-task computer vision, morphology-aware feature learning, uncertainty estimation, historical occurrence records, environmental analysis, and predictive machine learning, the platform will investigate how AI can contribute to more informative mosquito monitoring.

Its central ambition is to connect three types of intelligence:

- **Seeing:** Detecting and analysing mosquito specimens through computer vision.
- **Understanding:** Investigating the biological, environmental, temporal, and geographical information associated with mosquito observations.
- **Anticipating:** Estimating where environmental conditions may be more favourable for mosquito occurrence and where additional surveillance may be valuable.

The ultimate goal is to develop a scientifically evaluated, modular, and extensible AI platform that can support mosquito research, environmental monitoring, and public-health surveillance while providing a foundation for future research and potential real-world deployment.
