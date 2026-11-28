# Dataset register, licences and compatibility

Facts were verified on the original sources on **2026-11-27**: Zenodo/BioImage Archive APIs, licence files, and live GBIF/NASA POWER calls. Each was then re-checked by an independent fact-checking pass.
Anything not verified is marked **UNVERIFIED**. Machine-readable values live in `config.yaml → datasets`.

## Visual datasets

| | A. MosqVision-3K | B. AI Mosquito Alert Challenge 2023 | C. Mosquito Wing Image Repository |
|---|---|---|---|
| Source | Zenodo **10.5281/zenodo.14238701** | Zenodo **10.5281/zenodo.15063886** (not 10522893) | BioImage Archive **S-BIAD1478** (10.6019/S-BIAD1478); paper *Sci Data* 2025, 10.1038/s41597-025-05043-3 |
| Content | 3,000 JPEG 224×224; **1,081 unique**; about **645 independent photos** (verified mirror/rotation/zoom copies merged; Culex 20) | 10,357 citizen-science smartphone photos (challenge page says 10,700; gap unexplained). One zip of about 10.4 GB | Paper: 18,104 wing images / 10,500 specimens / 9 genera. Archive now: 28,122 Culicidae rows (v3 metadata) |
| Labels | Genus folder only (Aedes / Anopheles / Culex) | albopictus 4,612 · culex 4,563 · culiseta 622 · japonicus-koreicus 429 · **anopheles 84** · aegypti 47 | Hierarchical taxon (genus → species or species complex; species only when molecularly confirmed), sex, device, project, country, specimen ID |
| Annotations | None. No boxes, masks, location or date (no EXIF), even though the record claims "metadata and annotations" | **One bounding box per image** (CSV, corner coordinates). Extra mosquitoes in an image are unlabelled | **741 wing segmentation masks** (640×320, not binary). "Landmark labelled" flag on 5,691 images, but coordinate files **not found** |
| Domain | Lab and phone whole-body photos from 4 merged sources; genus confounded with background | Real-world phone photos, varied backgrounds, mostly European | Slide-mounted dissected wings under stereomicroscope (+ some iPhone macro). **Different domain** from whole-body photos |
| Licence | CC BY 4.0 on Zenodo; the **same zip is Apache-2.0 on Kaggle**. Upstream: Mendeley 10.17632/88s6fvgg2p.4 (CC BY 4.0), IEEE DataPort 10.21227/m05g-mq78 (CC BY 4.0), Dryad 10.5061/dryad.z08kprr92 (CC0), Mosquito Alert images ("CC by Mosquito Alert", version unstated) | **CC BY-NC-SA 4.0** (`license.txt`; the Zenodo metadata field says CC BY-NC 4.0, so treat it as the stricter BY-NC-SA). Credit "Mosquito Alert Community" | CC BY 4.0. The authors' classifier code repos have **no licence file**, so do not reuse that code |
| Commercial use | Allowed with attribution; per-image provenance unknown | **Not allowed.** Derived crops and masks must be shared under the same terms | Allowed with attribution |
| Detection | ✗ | ✓ single-class "mosquito" detector; multi-specimen detection cannot be evaluated | ✗ |
| Segmentation | ✗ | ✗ (only box-prompted pseudo-masks, which must be corrected and validated) | ⚠ wings only, 741 masks |
| Classification | ⚠ only with `split_v2`; Culex has about 20 independent photos | ✓ Aedes and Culex; **✗ Anopheles (84 images) is not enough for a robust class** | ✓ separate "wing mode" |
| Morphology attributes | ✗ | ✗ | ✓ venation research (landmarks UNVERIFIED) |
| Audit | `reports/dataset_audit/v1_baseline/V1_BASELINE_AUDIT.md` | `notebooks/01_dataset_audit_mosquito_alert.ipynb` (run in Colab) | `reports/dataset_audit/wing_repository/` |

### Supplementary sources (not planned training data; listed for provenance and possible later use)
- **Dryad Couret 2020** (CC0, 1,709 stereomicroscope lab images; 13 Anopheles, 2 Culex and 1 Aedes species; sex and strain labels). This is probably one of MosqVision-3K's upstream sources.
- **Mosquito Alert images, BioImage Archive S-BIAD249.** Labels: Aedes species, Culex, other, not sure. **No Anopheles.**
- **CulicidaeLab segmentation set** (Hugging Face `iloncka/mosquito-species-segmentation-dataset`, CC BY-SA 4.0, 7,498 pairs at 224×224). It is the only open **whole-body** mask set found. Image provenance and how the masks were made are undocumented, so audit it before any use.

### Rules that follow from the register
1. The datasets are **never merged blindly**. Every image carries `dataset`, `licence` and `group` columns, and every split is grouped (`split_v2`, specimen ID, near-duplicate group).
2. Anything trained on Dataset B is **non-commercial and share-alike**. This applies to the detector, the V2 classifier if it uses B, and the masks.
3. Dataset A is never used alone to report generalisation (see the V1 audit). External testing uses B, after the A↔B overlap check.
4. Wing images (C) stay in their own experiments, with splits grouped by specimen and project. Device is tested as a confounder.

## Environmental datasets

| Source | Facts (verified) | Consequences |
|---|---|---|
| **GBIF** occurrences | Search API: `limit` ≤ 300, `offset` ≤ 100,000. The **v1 species API is deprecated**: use `/v2/species/match` with a pinned `checklistKey` (Catalogue of Life XR is GBIF's default taxonomy since 2026). Taxonomy choice changes Moroccan Anopheles/Culex counts by about 166 records. Per-record licences are CC0 / CC BY / **CC BY-NC**. A citable DOI comes **only from a download** (needs a GBIF account) | The final dataset comes from a GBIF download with DOI. A licence column is kept per record |
| GBIF Morocco preview (live, 2026-11-27, filtered PRESENT, Backbone) | Aedes 250 · Anopheles 815 · Culex 1,052 · Culicidae 2,401. About **41% are ECDC VectorDistributionStatus** records (region-level expert status at polygon centroids, eventDate = publication date) | Those records are **excluded from point training** and used as region-level validation instead. Details: `reports/dataset_audit/gbif/` |
| **NASA POWER** daily point API | Parameters T2M, T2M_MAX, T2M_MIN, PRECTOTCORR, RH2M, WS2M, ALLSKY_SFC_SW_DWN; `community=AG`; fill value −999 (also returned for days not yet processed, with HTTP 200). Native grid **0.5° × 0.625°** (MERRA-2/GEOS-IT, from 1981); solar **1° × 1°** (from 1984). No licence stated: cite service, version and access date | Grid ≥ 0.5°; query once per native cell; mask −999 |
| ERA5-Land (optional) | 0.1°, hourly, 1950–present, CC BY; needs a Copernicus CDS account and token | Only if finer climate is justified |
| WorldClim 2.1 (optional) | 1970–2000 climatology; **non-commercial**; redistribution needs permission | Download in code; never commit the rasters |
| Open-Meteo (optional forecasts) | Free tier **non-commercial**; long or multi-variable requests count as several calls; CC BY 4.0 data with attribution link | Short-term forecasting only, as a labelled extension |
| CHIRPS (optional rainfall) | v2 public domain but **production ends after December 2026**; v3 is CC BY 4.0, 0.05° | Prefer v3 if rainfall resolution matters |

## Software licences that matter
- **Original MosquitoVision project code: MIT** (`LICENSE`). MIT does not grant rights to the datasets, pretrained weights, or third-party components listed here.
- **Ultralytics YOLOv8/YOLO11: AGPL-3.0.** Acceptable for an open-source research project: publish the code. Detectors with permissive licences (Apache/BSD), if ever needed: RT-DETR, YOLOX, torchvision.
- ConvNeXt and timm code: MIT / Apache-2.0. The ImageNet-pretrained weights have an unclear non-commercial status, so state "research and education use".
- SAM 2 (Apache-2.0), segmentation_models_pytorch (MIT), pytorch-grad-cam (MIT), Label Studio (Apache-2.0), CVAT (MIT), XGBoost / FastAPI / Next.js / React / Tailwind CSS (permissive licenses; retain each dependency's notices), scikit-learn / GeoPandas (BSD-3), Folium (MIT).

**Weights and derived data:** any model trained or fine-tuned on Dataset B, and the derived crops/masks, must remain non-commercial and comply with CC BY-NC-SA 4.0 share-alike and attribution requirements. Record training-data provenance in every model card. The existing V1 weights are associated with Dataset A; Dataset A's CC BY 4.0 record and its mixed upstream provenance still require attribution and a per-file provenance audit before commercial reuse.

**Overall:** a commercial version that uses Dataset B or weights trained on it needs new suitable training data or explicit permission from Mosquito Alert. The project MIT license does not remove this restriction.
