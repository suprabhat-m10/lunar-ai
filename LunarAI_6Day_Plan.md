# Lunar AI: 5 m → 1 m, 6-Day Execution Plan (1–6 Jan, submit 7 Jan 2027)

## 0. Rules for the LLM (paste this whole file at the start of every chat)

You are helping me BUILD one thing. Follow these rules.

1. Scope: ONLY 5 m lunar image → 1 m image, validated against real OHRC data.
   Hazard detection, elevation, slope and roughness are OUT OF SCOPE. Do not mention or design them.
2. Work only on the task for today's date in section 5. Do not start another day's work.
3. Every answer must end in code or a command that produces a named output file.
4. Investigation limit: 2 attempts or 60 minutes per error. Then use the fallback written for that task.
5. Exactly ONE smoke test in the whole project (Day 3). After it passes, the next run is full training.
6. Do not redesign the model or add new libraries or datasets unless a task fails its gate.
7. Do not ask me to re-verify anything marked DONE.
8. Never call interpolated or model-generated pixels "ground truth".
9. If you don't know a file name or function in my repo, ask me to paste it. Do not invent it.

## 1. What we are building

- Input: Chandrayaan-2 TMC-2 image, nominal 5 m.
- Target (reference): OHRC image (20 Mar 2022, 0.25 m) area-averaged to 1 m. This is real observed detail.
- Output: model prediction on a 1 m grid.
- Baseline to beat: bicubic ×5.

Why stereo is not on the critical path: an image target needs no DEM. Stereo is needed for a 1 m
ELEVATION reference. So the March image can be the reference without stereo.
This changes the earlier "stereo-derived reference surface" wording. CONFIRM WITH MENTOR ON DAY 1.
If they require elevation, this plan does not deliver it.

## 2. Status on 31 Dec 2026

DONE: OHRC 20 Mar 2022 image found (12000 × 101074 px); TMC-2 overlap identified; ISIS 10.0.0,
ASP 3.8.0, ALE 2.0.0 installed; OHRC import works; disparity diagnostics run (r = 0.427).

NOT DONE: camera model, validated stereo DEM, paired 5 m / 1 m dataset, training, validation.

CHECK FIRST: recorded "north latitude" 4.9768 is smaller than "south latitude" 5.8343. Either the
labels are swapped or these are southern latitudes. Verify in the geometry XML/CSV.

## 3. Architecture

```
TMC-2 5 m ortho ──────────────┐
                              ├─ co-register ─► patch pairs ─► split by area
OHRC 0.25 m + geometry CSV ───┘                 LR 48×48         train / val / test
   (map-project, average to 1 m)                HR 240×240

Pretrain: OHRC 1 m downsampled to 5 m → OHRC 1 m   (synthetic, many clean pairs)
Finetune: real TMC-2 5 m → OHRC 1 m                (real pairs)
Model:    existing hybrid CNN / SwinIR, L1 loss
Optional: ESRGAN adversarial stage (only if the L1 model already beats bicubic)
Evaluate: PSNR, SSIM, gradient error vs bicubic, on the held-out real test area
```

## 4. Folder structure (proposed; map onto the existing repo)

```
LunarAI/
  data/raw/        original downloads, never edited
  data/aligned/    ohrc_1m.tif, tmc2_5m.tif (same projection, same extent)
  data/patches/    train/ val/ test/  (lr/, hr/)
  src/             01_project.py 02_coregister.py 03_patches.py
                   04_train.py 05_evaluate.py 06_infer.py
  configs/train.yaml
  runs/            checkpoints and logs
  results/         metrics.csv, figures/
  STATUS.md        updated at the end of each day
```

## 5. Day-by-day

### Day 1, Fri 1 Jan: aligned images
- Ask mentor: is an OHRC image reference acceptable for the prototype?
- Confirm a TMC-2 image covers the March OHRC footprint, with usable lighting and no large gap.
- Georeference OHRC from its geometry CSV (ground control points + gdalwarp), lunar CRS.
  This needs no camera model. Resample to 1 m with `-r average`.
- Put TMC-2 in the same CRS and crop both to the common area.
- Output: `data/aligned/ohrc_1m.tif`, `tmc2_5m.tif`.
- Gate: craters visibly overlap in an overlay. If TMC-2 does not cover the area, fix that before anything else.

### Day 2, Sat 2 Jan: co-registration and dataset
- Feature-match TMC-2 to OHRC (downsampled to 5 m); apply a shift/affine or local correction.
- Cut LR 48×48 / HR 240×240 pairs. Drop shadowed, empty or badly matched patches.
- Split by contiguous north–south blocks: 70 % train, 15 % val, 15 % test, with a gap between blocks.
  The same split applies to synthetic pairs.
- Normalise LR and HR using statistics from the LR patch only.
- Output: `data/patches/`, `results/alignment_report.csv`.
- Gate (proposed): median misalignment ≤ 2.5 m. If not, correct patch by patch and drop outliers.

### Day 3, Sun 3 Jan: training starts
- Check which model code actually runs. Use that. Do not repair a missing branch today.
- The ONE smoke test: 100 iterations. Record seconds per iteration and memory use.
- Compute how many iterations fit overnight, set that number, start synthetic pretraining.
- Output: `runs/pretrain/best.pt`.
- Gate: validation loss falls. If out of memory, halve batch size; do not change the model.

### Day 4, Mon 4 Jan: real-data finetune
- Finetune from the pretrain checkpoint on real pairs; keep the best validation checkpoint.
- Run bicubic on the same validation patches.
- Output: `runs/finetune/best.pt`, `results/val_metrics.csv`.
- Gate: beats bicubic on validation. If not, check alignment first, then lower the learning rate.

### Day 5, Tue 5 Jan: freeze and test
- Optional ESRGAN stage only if Day 4 passed. Keep it only if it adds no false craters on validation.
- FREEZE the model by evening. Then run the test set once.
- Output: `results/test_metrics.csv`, side-by-side figures (5 m, bicubic, model, OHRC 1 m),
  including failure cases.

### Day 6, Wed 6 Jan: prototype and report
- `06_infer.py`: input a 5 m tile, output a 1 m GeoTIFF.
- Simple demo, README, short report with limitations, backup of weights and results.
- No new training.

### Thu 7 Jan: submit. No code changes.

## 6. Stereo side track (optional, stops at end of Day 2)

Do not hand-edit focal-length kernels. Use the USGS OHRC recipe in a FRESH conda environment:
ISIS 10.0.0_RC2, ALE ≥ 1.1.3, SpiceQL ≥ 1.2.7, usgscsm, then
`downloadIsisData base $ISISDATA` and `downloadIsisData chandrayaan2 $ISISDATA`,
then `isisimport` → `spiceinit` → `isd_generate -k`.
Guide: https://astrogeology.usgs.gov/docs/getting-started/csm-stack/ingesting-ohrc/

Note: kernels may not cover every acquisition date, and others have reported OHRC camera-model
trouble. If there is no working camera model by the end of 2 Jan, STOP and list it as future work.

## 7. What we may claim

- Yes: "5 m → 1 m super-resolution trained and tested against OHRC imagery" (once test results exist).
- No: "1 m elevation", "metre-level accuracy", or "all detail in the output is real".
  5× super-resolution can invent features.
- Limitation to state: one reference observation over one area, so generalisation is not shown.

## 8. Daily prompt

> Today is Day __. STATUS.md says: __. Do only today's tasks from section 5.
> Give me the first script, its exact run command and the expected output. Then wait for my result.