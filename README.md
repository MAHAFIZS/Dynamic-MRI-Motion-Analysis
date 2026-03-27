\# Dynamic MRI Motion Estimation and Spatio-Temporal Analysis



\## Overview

This project presents a Python-based pipeline for motion estimation and spatio-temporal analysis in dynamic Magnetic Resonance Imaging (MRI) data. It demonstrates how physiological motion can be analyzed using real MRI volumes in NIfTI format.



The pipeline loads real MRI data, extracts temporal frames, estimates motion using optical flow, and performs quantitative analysis of motion patterns.



\---



\## Motivation

Dynamic MRI is affected by physiological motion such as breathing and organ movement. Accurate motion estimation is important for:



\- motion compensation in reconstruction

\- spatio-temporal analysis of dynamic MRI

\- real-time and adaptive imaging methods

\- quantitative analysis of physiological processes



This project explores these challenges through a simplified but realistic motion estimation pipeline.



\---



\## Features

\- Real MRI data loading using NIfTI format

\- Support for both 3D and 4D MRI volumes

\- Frame-to-frame motion estimation using dense optical flow

\- Motion region detection using smoothed magnitude thresholding

\- Centroid tracking of motion regions

\- Quantitative motion analysis (mean, max, std, motion area)

\- Temporal motion trend visualization



\---



\## Methodology



\### 1. Data Loading

MRI data is loaded using `nibabel` and normalized.  

\- 4D data → treated as temporal sequence  

\- 3D data → slices treated as pseudo-temporal sequence  



\### 2. Motion Estimation

Dense optical flow (Farneback method) is used to estimate pixel-wise motion between consecutive frames.



\### 3. Motion Masking

Motion magnitude is smoothed and thresholded to identify active motion regions.



\### 4. Centroid Tracking

The center of motion is computed for each frame to track motion evolution.



\### 5. Quantitative Analysis

The following metrics are computed:

\- Mean displacement

\- Maximum displacement

\- Standard deviation

\- Motion area ratio



\---



\## Example Output

The pipeline generates:



\- MRI sequence preview

\- Optical flow visualization

\- Motion magnitude heatmap

\- Motion mask with centroid

\- Motion metrics over time

\- Centroid trajectory plots



\---



\## Results

The project successfully demonstrates motion estimation on real MRI data, including extraction of motion regions and computation of quantitative motion metrics.



Example (sample dataset):

\- Frame pairs analyzed: 1  

\- Mean displacement: \~0.03  

\- Motion area ratio: \~0.26  



\---



\## Installation



```bash

pip install -r requirements.txt





Usage



python src/dynamic\_mri\_motion\_analysis.py





Project Structure



dynamic-mri-motion-analysis/

├── data/

│   └── example4d.nii

├── output/

├── src/

│   └── dynamic\_mri\_motion\_analysis.py

├── requirements.txt

└── README.md





Future Work



This project can be extended toward more advanced MRI research topics:



Use of real dynamic MRI (cine MRI) with multiple time frames

Deep learning-based motion estimation

Integration with reconstruction pipelines

Multi-modal imaging analysis

Real-time streaming and adaptive imaging methods

Relevance to Research



This project aligns with key challenges in modern MRI research:



spatio-temporal processing of dynamic data

motion estimation under physiological conditions

quantitative analysis of motion patterns

development of AI-assisted imaging pipelines

Author



M A Hafiz

Medical Engineering Graduate | MRI \& Biomedical Image Analysis

