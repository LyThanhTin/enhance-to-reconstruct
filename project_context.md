# Project 1 --- Image Preprocessing for Improved Multi-View 3D Reconstruction

## 1. Title

**Image Preprocessing for Improved Multi-View 3D Reconstruction: A Study
of Contrast Enhancement and Denoising Techniques**

------------------------------------------------------------------------

## 2. Goal

The goal of this project is to investigate whether suitable image
preprocessing techniques can improve the quality and reliability of
multi-view 3D reconstruction.

Images captured in real-world environments may contain low contrast,
uneven illumination, sensor noise, or other visual degradations. These
conditions can make local image structures less distinctive and may
affect the feature extraction and matching stages used by
Structure-from-Motion (SfM) systems. Since these stages influence camera
registration and 3D geometry estimation, the quality of the input images
may ultimately affect the reconstruction.

This project will develop and evaluate an image preprocessing pipeline
before running the processed images through **COLMAP**. COLMAP will
remain responsible for feature extraction, feature matching, geometric
verification, SfM, and (if feasible) Multi-View Stereo (MVS). The
project will focus on the image-processing stage rather than
reimplementing COLMAP's reconstruction algorithms.

The main approach will investigate **CLAHE-based local contrast
enhancement**, with other preprocessing techniques used as baselines or
supporting methods.

A successful project should:

1.  characterize selected image-quality issues in a multi-view image
    set;
2.  implement and compare suitable image preprocessing techniques;
3.  select and justify a preprocessing approach for challenging image
    conditions;
4.  evaluate how preprocessing affects COLMAP's reconstruction process;
5.  analyze cases where preprocessing improves, does not affect, or
    degrades reconstruction;
6.  provide reproducible code and experimental configurations.

### Recommended research questions

The project should answer at least the following questions:

**RQ1.** How do contrast enhancement and denoising techniques affect the
visual characteristics and local feature availability of multi-view
images?

**RQ2.** Does CLAHE-based local contrast enhancement improve the
performance of COLMAP reconstruction when the input images suffer from
low contrast or uneven illumination?

**RQ3.** How do preprocessing parameters, such as CLAHE clip limit and
tile-grid size, affect reconstruction results?

A useful additional question, if time permits, is:

**RQ4.** Does combining contrast enhancement with denoising provide
additional benefits, or can preprocessing remove image details that are
useful for feature matching?

------------------------------------------------------------------------

## 3. Detailed Plan

### Stage 1 --- Scope definition and dataset preparation

**Week 1**

Choose one small, static scene that can be represented by a set of
overlapping RGB images.

Recommended scope:

-   use one indoor scene, architectural object, or small outdoor scene;
-   use approximately **20--80 RGB views**, depending on scene
    complexity;
-   ensure that the images contain sufficient overlap and viewpoint
    variation;
-   use the same source image set for all preprocessing configurations;
-   avoid mixing images of different scene states or objects that have
    changed over time.

A dataset with reference geometry is preferable for quantitative
reconstruction evaluation. Possible candidates include:

-   **ETH3D**, for multi-view stereo and reconstruction evaluation;
-   **DTU Multi-View Stereo**, for controlled multi-view reconstruction
    experiments;
-   **ScanNet**, if an indoor RGB sequence is preferred and its
    available geometry is suitable for the selected evaluation.

A small self-captured image sequence can also be used for a practical
demonstration. If no reliable ground-truth geometry is available,
reconstruction diagnostics should be reported separately from geometric
accuracy.

To investigate challenging image conditions in a controlled way, create
degraded copies of the original images. For example:

-   reduce local or global contrast;
-   apply brightness changes or non-uniform illumination simulations;
-   add controlled levels of Gaussian noise.

Keep the original images as a reference condition. Apply the same
degradation parameters consistently across the corresponding multi-view
sequence so that the experiment remains controlled.

**Deliverables**

-   selected scene and original RGB image set;
-   documented image-selection procedure;
-   original and degraded image subsets;
-   dataset description and visualization of selected views.

------------------------------------------------------------------------

### Stage 2 --- Image quality assessment and degradation

**Weeks 2--3**

Before applying preprocessing, characterize the input images and define
the image conditions to be investigated.

Measure selected image properties, such as:

-   **Brightness:** mean or median grayscale intensity;
-   **Contrast:** standard deviation of grayscale intensity or RMS
    contrast;
-   **Sharpness:** variance of the Laplacian as a simple focus measure;
-   **Noise:** an estimated noise level, where appropriate;
-   **Resolution:** image dimensions and any resizing applied.

These measurements are intended to describe the experimental inputs.
They should not be treated as universal measures of perceptual image
quality.

Create controlled degraded image sets from the original images.
Prioritize the following conditions:

1.  **Low contrast:** compress the image intensity range;
2.  **Uneven illumination / brightness variation:** modify brightness or
    apply a gradual illumination field;
3.  **Noise:** add controlled Gaussian noise.

Blur may be included as an optional condition, but it should not be the
main target of CLAHE because contrast enhancement cannot recover details
that have already been lost through strong blur.

The original, degraded, and preprocessed versions must preserve the same
image dimensions and file correspondence.

**Deliverables**

-   image-quality assessment module;
-   controlled image-degradation module;
-   quality statistics for each image condition;
-   visual comparison of original and degraded images.

------------------------------------------------------------------------

### Stage 3 --- Survey and implementation of preprocessing techniques

**Weeks 3--5**

Survey image-processing techniques that may improve the input conditions
relevant to feature-based multi-view reconstruction.

The project should focus on a manageable set of methods.

#### Method A --- Histogram Equalization

Global Histogram Equalization redistributes image intensity values to
improve global contrast.

It will serve as a baseline for comparison with local contrast
enhancement.

#### Method B --- CLAHE (Contrast Limited Adaptive Histogram Equalization)

CLAHE divides an image into local regions and performs adaptive
histogram equalization within each region. Contrast limiting is used to
reduce excessive amplification of noise.

**CLAHE will be the primary selected approach** because local contrast
enhancement may be more suitable than global equalization when different
regions of an image have different illumination or contrast
characteristics.

Investigate parameters such as:

-   clip limit;
-   tile-grid size;
-   grayscale versus luminance-channel processing.

For color images, avoid applying independent equalization to all RGB
channels without considering possible color shifts. A luminance-oriented
color-space implementation, such as applying CLAHE to the L channel in
LAB, is a suitable option to investigate.

#### Method C --- Gamma Correction

Gamma correction modifies image intensity non-linearly and can be used
to brighten or darken images.

It will serve as a baseline for investigating global brightness
adjustment.

#### Method D --- Denoising

Investigate one or two denoising methods, for example:

-   Gaussian or Median Filtering as simple baselines;
-   Non-Local Means Denoising as a more advanced method.

Denoising should be evaluated carefully because excessive smoothing may
remove small corners, edges, and textures that are useful for feature
detection.

#### Proposed preprocessing configurations

At minimum, compare:

1.  original images (no preprocessing);
2.  Histogram Equalization;
3.  CLAHE;
4.  Gamma Correction.

If time permits, add:

5.  denoising only;
6.  CLAHE followed by denoising.

The project should not assume that every preprocessing operation
improves reconstruction. Some operations may improve visual appearance
while reducing the number or distinctiveness of useful local features.

**Deliverables**

-   preprocessing modules;
-   configurable CLAHE implementation;
-   implementations of selected baseline methods;
-   parameter configurations;
-   side-by-side image comparisons.

------------------------------------------------------------------------

### Stage 4 --- COLMAP reconstruction

**Weeks 5--7**

Use **COLMAP** as the reconstruction engine for all experimental
conditions.

For each input condition, run the same reconstruction workflow:

1.  feature extraction;
2.  feature matching and geometric verification;
3.  Structure-from-Motion (SfM);
4.  camera pose estimation;
5.  sparse point-cloud reconstruction;
6.  Multi-View Stereo (MVS), if computationally feasible.

The project should understand the role of these stages, but it does not
need to reimplement them. The central experimental variable is the
preprocessing applied before COLMAP receives the images.

To make the comparison fair:

-   use the same source views for every condition;
-   keep COLMAP settings fixed across conditions wherever possible;
-   use the same camera model and image-resizing policy;
-   document any settings that must differ;
-   keep output folders separate for each preprocessing configuration;
-   record software versions, parameters, and random seeds where
    applicable.

Do not assume that a larger number of reconstructed points automatically
means a better reconstruction. Additional points may be noisy or
geometrically inaccurate.

**Deliverables**

-   reproducible COLMAP execution scripts or documented commands;
-   sparse reconstruction for each experimental condition;
-   dense reconstruction when feasible;
-   camera-registration and reconstruction statistics.

------------------------------------------------------------------------

### Stage 5 --- Reconstruction evaluation

**Weeks 7--9**

Evaluate the effect of preprocessing at both image level and
reconstruction level.

#### A. Image-level evaluation

Compare the original, degraded, and preprocessed images using
appropriate measurements:

-   brightness statistics;
-   contrast statistics;
-   sharpness measures;
-   estimated noise level;
-   PSNR and SSIM when a synthetically degraded image can be compared
    with its original clean counterpart.

These metrics describe changes in the images. They do not, by
themselves, establish that a preprocessing method improves 3D
reconstruction.

#### B. COLMAP reconstruction diagnostics

Record and compare:

-   number and percentage of registered images;
-   number of sparse 3D points;
-   mean reprojection error;
-   number of observations / tracks, where available;
-   visual coverage and completeness of the reconstructed scene;
-   dense point-cloud quality, if MVS is performed.

These are useful reconstruction diagnostics, but they should not all be
interpreted as direct measures of geometric accuracy.

#### C. Geometric evaluation with ground truth

If reference geometry is available and can be aligned reliably with the
reconstruction, evaluate geometric quality using suitable metrics, such
as:

-   point-to-surface or nearest-neighbor distance;
-   Chamfer distance;
-   precision and recall at a defined distance threshold;
-   completeness.

Use the same alignment and evaluation procedure for all experimental
conditions.

If ground-truth geometry is unavailable, report reconstruction
diagnostics and qualitative comparisons. Clearly state that these
results do not prove absolute geometric accuracy.

**Deliverables**

-   image-level metric tables;
-   reconstruction diagnostic tables;
-   geometric evaluation, if reference geometry is available;
-   visual comparisons of point clouds and camera coverage;
-   analysis of failure cases.

------------------------------------------------------------------------

### Stage 6 --- Controlled experiments

**Weeks 9--11**

The experiments should isolate the effect of preprocessing rather than
changing several unrelated factors at once.

#### Experiment A --- Contrast enhancement comparison

Use low-contrast input images and compare:

-   no preprocessing;
-   Histogram Equalization;
-   CLAHE;
-   Gamma Correction.

Evaluate both image-level changes and the resulting COLMAP
reconstruction.

This is the main experiment of the project.

#### Experiment B --- CLAHE parameter analysis

Investigate how CLAHE parameters affect the result.

For example, compare several:

-   clip-limit values;
-   tile-grid sizes.

Use a manageable parameter grid. Avoid selecting the best configuration
based only on visual appearance; consider both image-level behavior and
reconstruction results.

#### Experiment C --- Denoising under noisy conditions

Add controlled noise to the original images and compare:

-   no denoising;
-   Gaussian or Median Filtering;
-   Non-Local Means Denoising, if feasible.

Investigate whether denoising improves reconstruction or removes useful
local image details.

#### Experiment D --- Combined preprocessing

If time permits, compare:

-   CLAHE only;
-   denoising only;
-   CLAHE followed by denoising.

This experiment should investigate whether combining operations provides
a benefit beyond applying each operation independently.

#### Experimental controls

For meaningful comparisons:

-   use identical image views and image dimensions across conditions;
-   preserve the same camera and reconstruction settings;
-   change only the preprocessing configuration within each experiment;
-   repeat runs if the selected COLMAP configuration introduces
    non-deterministic variation;
-   document failed reconstructions rather than silently excluding them.

**Deliverables**

-   experiment protocol and configuration files;
-   quantitative result tables and plots;
-   visual comparison of reconstruction outputs;
-   discussion of which conditions benefit from preprocessing and which
    do not.

------------------------------------------------------------------------

### Stage 7 --- Final integration and report

**Weeks 12--13**

Integrate the image-processing and reconstruction workflow:

\[ `\text{Original RGB images}`{=tex} `\rightarrow`{=tex}
`\text{Image quality assessment}`{=tex} `\rightarrow`{=tex}
`\text{Controlled degradation}`{=tex} `\rightarrow`{=tex}
`\text{Image preprocessing}`{=tex} `\rightarrow`{=tex}
`\text{COLMAP SfM/MVS}`{=tex} `\rightarrow`{=tex}
`\text{Reconstruction evaluation}`{=tex} \]

The final report should explain:

-   the reconstruction problem and motivation;
-   the surveyed image-processing techniques;
-   the reason for selecting CLAHE as the primary approach;
-   the preprocessing implementation and parameters;
-   the COLMAP reconstruction workflow;
-   the experimental design and controls;
-   image-level and reconstruction-level results;
-   limitations, failure cases, and possible improvements.

The final demonstration should show:

-   original and degraded images;
-   preprocessed images from the selected methods;
-   image-quality measurements;
-   COLMAP camera registration and sparse reconstruction;
-   dense point clouds, if available;
-   quantitative comparisons across preprocessing configurations.

**Expected final output**

A reproducible image-preprocessing and evaluation pipeline that takes a
multi-view RGB image set, applies configurable enhancement or denoising
methods, runs COLMAP reconstruction under controlled settings, and
reports how the preprocessing choices affect the resulting
reconstruction.

------------------------------------------------------------------------

## 4. Recommended Technical Structure

A clean implementation can be organized approximately as:

``` text
project/
├── data/
│   ├── original/
│   ├── degraded/
│   └── preprocessed/
├── preprocessing/
│   ├── image_quality.py
│   ├── image_degradation.py
│   ├── histogram_equalization.py
│   ├── clahe.py
│   ├── gamma_correction.py
│   └── denoising.py
├── reconstruction/
│   ├── run_colmap.py
│   └── colmap_io.py
├── evaluation/
│   ├── image_metrics.py
│   ├── reconstruction_metrics.py
│   └── experiment_analysis.py
├── visualization/
│   ├── visualize_images.py
│   ├── visualize_camera_poses.py
│   └── visualize_pointcloud.py
└── experiments/
    ├── experiment_config.yaml
    └── run_experiments.py
```

Recommended libraries:

-   **OpenCV:** image enhancement, filtering, image-quality
    measurements, and image I/O;
-   **COLMAP:** feature-based SfM and MVS reconstruction;
-   **Open3D:** point-cloud loading, processing, alignment, and
    visualization;
-   **NumPy / SciPy:** numerical operations;
-   **Matplotlib:** plots and result visualization;
-   **Pandas:** experiment tables and metric summaries;
-   **PyYAML:** experiment configuration.

COLMAP should be treated as the main reconstruction system, not as a
library that the project needs to reproduce. OpenCV should implement the
preprocessing methods that are the focus of this study.

------------------------------------------------------------------------

## 5. Related References

### Image processing and enhancement

1.  **Gonzalez, R. C. & Woods, R. E. *Digital Image Processing*.**\
    A general reference for image enhancement, histogram processing,
    filtering, and image restoration.

2.  **Zuiderveld, K. (1994). *Contrast Limited Adaptive Histogram
    Equalization*.**\
    Foundational reference for CLAHE and contrast-limited adaptive
    histogram equalization.

3.  **Pizer, S. M. et al. (1987). *Adaptive Histogram Equalization and
    Its Variations*.**\
    Background on adaptive histogram equalization and local contrast
    enhancement.

4.  **Buades, A., Coll, B., & Morel, J.-M. (2005). *A Non-Local
    Algorithm for Image Denoising*. CVPR 2005.**\
    Reference for Non-Local Means denoising.

### Feature-based 3D reconstruction

5.  **Lowe, D. G. (2004). *Distinctive Image Features from
    Scale-Invariant Keypoints*. International Journal of Computer
    Vision.**\
    Background on SIFT features, which are used in many feature-based
    image-matching systems.

6.  **Schönberger, J. L. & Frahm, J.-M. (2016). *Structure-from-Motion
    Revisited*. CVPR 2016.**\
    Core reference for the incremental SfM pipeline used by COLMAP.\
    https://openaccess.thecvf.com/content_cvpr_2016/html/Schonberger_Structure-From-Motion_Revisited_CVPR_2016_paper.html

7.  **Schönberger, J. L., Zheng, E., Pollefeys, M., & Frahm, J.-M.
    (2016). *Pixelwise View Selection for Unstructured Multi-View
    Stereo*. ECCV 2016.**\
    Relevant reference for multi-view stereo reconstruction.\
    https://colmap.github.io/

8.  **COLMAP documentation --- Structure-from-Motion and Multi-View
    Stereo.**\
    Implementation reference for reconstruction workflows,
    configuration, and data formats.\
    https://colmap.github.io/

### Datasets and 3D evaluation

9.  **Schöps, T. et al. (2017). *A Multi-View Stereo Benchmark with
    High-Resolution Images and Multi-Camera Videos*. CVPR 2017
    (ETH3D).**\
    Reference for multi-view stereo data and evaluation.

10. **Aanæs, H. et al. (2016). *Large-Scale Data for Multiple-View
    Stereopsis*. International Journal of Computer Vision (DTU
    dataset).**\
    Reference for the DTU Multi-View Stereo dataset and evaluation
    setting.

11. **Dai, A. et al. (2017). *ScanNet: Richly-Annotated 3D
    Reconstructions of Indoor Scenes*. CVPR 2017.**\
    Potential source of indoor RGB sequences and reference scene
    information.\
    https://openaccess.thecvf.com/content_cvpr_2017/html/Dai_ScanNet_Richly-Annotated_3D_CVPR_2017_paper.html

12. **Zhou, Q.-Y., Park, J., & Koltun, V. (2018). *Open3D: A Modern
    Library for 3D Data Processing*.**\
    Software reference for point-cloud processing and visualization.\
    https://arxiv.org/abs/1801.09847

------------------------------------------------------------------------

## 6. Scope Priorities

To keep the project feasible within one semester, priorities should be:

**Must have**

1.  one suitable multi-view RGB image set;
2.  image-quality assessment for selected image conditions;
3.  controlled low-contrast image generation or selection;
4.  implementation of Histogram Equalization, CLAHE, and Gamma
    Correction;
5.  CLAHE as the primary selected approach, with documented parameter
    choices;
6.  COLMAP reconstruction for the original and preprocessed image sets;
7.  at least two controlled experiments;
8.  quantitative and qualitative reconstruction comparison;
9.  reproducible source code and experiment configurations.

**Should have**

1.  controlled noise experiments;
2.  one or more denoising methods;
3.  CLAHE parameter analysis;
4.  dense MVS reconstruction;
5.  geometric evaluation against reference geometry.

**Optional extensions**

1.  combined CLAHE and denoising pipeline;
2.  additional image enhancement methods;
3.  adaptive preprocessing based on image-quality measurements;
4.  experiments on more than one scene;
5.  analysis of how preprocessing affects different image regions or
    viewpoints.

The project should prioritize a **controlled and reproducible
experiment** over implementing many enhancement methods. The central
result should be an evidence-based assessment of when image
preprocessing helps multi-view 3D reconstruction, when it has little
effect, and when it can make the reconstruction worse.
