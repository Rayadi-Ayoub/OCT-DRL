# DATASET DOWNLOAD MANIFEST (2026-10-19)

## Source (official only)

- DOI: 10.6084/m9.figshare.30582035 (resolves to version DOI
  **10.6084/m9.figshare.30582035.v1**)
- Figshare article ID: **30582035**
- Title: "Comprehensive 3D Optical Coherence Tomography Dataset for AMD and
  DME: Facilitating Deep-Learning-Based 3D Segmentation"
- Version: **v1** (the only version; published 2025-12-11, never modified)
- No unofficial mirror used.

## File

| field | value |
|---|---|
| name | AMD_DME_3D_Dataset.7z |
| file id | 59443823 |
| size | **19,649,824,069 bytes** |
| md5 (supplied = computed by Figshare) | **0eb543cbaddd610228993304a6f21ccf** |
| download URL | https://ndownloader.figshare.com/files/59443823 |

## Historical correspondence

- The size **exactly matches** the historical download record
  (19,649,824,069 bytes), so this is the same release the project
  historically used. The historical archive's checksum was never recorded
  (archive deleted after extraction); the official Figshare md5 above now
  serves as the reference checksum for this identical-size file. It is NOT
  claimed to be a hash of the historical file itself — it is the checksum
  of the current official release, which byte-size-matches the historical
  one.
- The associated publication reports 224 OCT volumes. However, the version
  of the publicly available archive downloaded for this work contained 192
  extractable volumes. Historical experiments in this project were
  therefore performed on the available 192-volume release.

## Download

- Destination: `data/raw_current_figshare_release/AMD_DME_3D_Dataset.7z`
  (separate from processed data; historical artifacts untouched).
- Method: `curl -L -C -` (resumable), log: `download.log` in the same
  directory.
- Post-download verification: byte size + md5 + sha256 appended to
  `download.log` (results recorded in `reports/PROJECT_RESTORATION_2026.md`).

## Disk budget (checked before download)

78 GB free on C:. Required: ~19.7 GB archive + ~6 GB processed npz +
per-volume extraction temp (chunked, temp deleted per batch). Peak ≈ 30 GB.
Sufficient.
