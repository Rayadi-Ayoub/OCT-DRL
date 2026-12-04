# Datasets

## Primary: Huang et al. 2026 (SS-OCT, AMD / DME)
* Paper: W. Huang, L. Qin, M. Xu, H. Zheng, Y. Gan, S. Pei, R. Wu, Y. Liu, J. Zhong, G. Ni, "Comprehensive 3D optical coherence tomography dataset for AMD and DME: facilitating deep-learning-based 3D segmentation", *Scientific Data* 13, 224 (2026). doi:10.1038/s41597-025-06497-1
* Data: figshare, doi:10.6084/m9.figshare.30582035 (archive `AMD_DME_3D_Dataset.7z`)
* Volumes used: 192 (104 with lesion masks, 88 without); 512 B-scans per volume. Naming `AMD0101` = case AMD01, eye 01.
* Masks are used **only** for evaluation and for training-time reward shaping, never in the agent state.

## External: NEH (Noor Eye Hospital, SD-OCT)
* R. Rasti, H. Rabbani, A. Mehri, F. Hajizadeh, "Macular OCT classification using a multi-scale convolutional neural network ensemble", *IEEE TMI* 37(4), 1024–1034 (2018). doi:10.1109/TMI.2017.2780115
* Cohort used: 98 binary volumes (48 AMD, 50 DME, cohort lists in the NEH external-validation folder) + 50 normal (out-of-distribution check only). 17–73 B-scans per volume, no masks.
* Labelled "development-aware": the cohort informed design choices, so it is a consistency check, not confirmatory external validation.

## What is in Git
Only identifiers and labels (split CSVs, fold assignment, cohort list) and result summaries. No image, mask, embedding or checkpoint. Check each dataset's licence before redistributing any derived file.
