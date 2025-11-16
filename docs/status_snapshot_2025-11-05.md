# Surface AAE Project — Status Snapshot (2025-11-05)

## HPC Jobs & Training
- **Active jobs:** `1621500` (partition `cs`, CPU, 4 cores, 32 GB) and `1623747` (partition `rtx8000`, 1 GPU, 8 cores, 64 GB) — both currently `PENDING (Priority)`.
- **Check queue:** `ssh greene 'squeue -j 1621500,1623747'`
- **Job details:** `ssh greene 'scontrol show job <JOBID>'`
- **Historical status:** `ssh greene 'sacct -j <JOBID> --format=JobID,State,Elapsed,Start,End'`
- **Logs:** `/scratch/sxr203/surface_project/surfAAE.<JOBID>.out` and `.err`
- **Model outputs:** `/scratch/sxr203/surface_project/models/` (current targets: `surface_aae.pt`, `surface_aae_gpu.pt`)

## Data Locations
- **Surface tensors:** `/scratch/sxr203/surface_project/surfaces/<ticker>/<YYYY-MM-DD>.npz`
- **Local mirror:** `data_cache/surfaces/` inside repo (sync before reruns)
- **Raw archive:** `/scratch/sxr203/surfaces_full_oct28_nov29.tgz`
- **Massive/Polygon S3 (for refresh):**
  - Endpoint `https://files.massive.com`
  - Bucket `flatfiles`
  - Path pattern `us_options_opra/minute_aggs_v1/{YYYY}/{MM}/{YYYY-MM-DD}.csv.gz`

## Repo & Environment
- **Repo root:** `/scratch/sxr203/surface_project/repo`
- **Slurm scripts:** `/scratch/sxr203/surface_project/repo/slurm/`
- **Training entrypoint:** `scripts/train_surface_aae.py`
- **Scoring entrypoint:** `scripts/score_surface_aae.py`
- **Python env:** `/scratch/sxr203/surface_project/.venv` (auto-created by Slurm scripts via `requirements.txt`)
- **Credentials:** set `MASSIVE_API_KEY`, `MASSIVE_S3_ACCESS_KEY`, `MASSIVE_S3_SECRET`, `MASSIVE_S3_ENDPOINT`

## Year-Later Checklist
1. Confirm Massive credentials are still valid; rotate keys if expired.
2. Verify `/scratch/sxr203/surface_project` is intact; rehydrate from local repo or archive if needed.
3. Check `sacct` for any completed jobs to review outcomes; rerun training if none completed.
4. Rebuild surfaces from flat files if newer month is required (`scripts/build_surfaces.py`).
5. Run latest training script (CPU or GPU Slurm variant) and generate new anomaly scores for regime detection.
6. Document findings in `docs/` and update this snapshot with latest job IDs and data spans.

Keep this file updated so future contributors know where to inspect job history, data, and competition progress.
