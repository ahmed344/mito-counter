# mito-counter
Count mitochondria in electron microscopy images.

## Current DMD 1× analysis

Run `python -B -m dmd_1x run` from the repository root in the mito-counter Dev Container.
The [DMD guide](dmd_1x/README.md) covers the 498-field pipeline, final measurements,
reviewed exclusions and reports. The [tests](dmd_1x/tests/) and
[visualizations](dmd_1x/visualizations/) have separate directories.

## Papers using mito-counter

- Giry, Abdelrahman et al. *Ultrastructure characterisation of extraocular myofiber mitochondria reveals distinct morphological and spatial remodeling in dystrophin-deficient condition*. Start with `./dmd_1x/reproduce build`. The [study guide](dmd_1x/README.md#reproduce-the-dmd-rat-tem-study) explains how to process a raw TEM image and regenerate Tables 1–6 and the source plots for Figures 2–5 and Additional files 1–4.

## Recut training tiles

If you need to recut image tiles based on the `-LOC-` coordinates embedded in the
filenames while leaving masks untouched, run:

```
python /workspaces/mito-counter/recut_tiles.py \
  --training-root /workspaces/mito-counter/training_data \
  --source-root /workspaces/mito-counter/data/HDD/Data/Calpaine_3/Processed
```

## Empanada napari troubleshooting

If the napari plugin is slow or hits CUDA out-of-memory (OOM), it usually means the
plugin is trying to run the full image or very large tiles on the GPU. The same
model can appear fast in a script if it uses smaller inputs, fewer tiles, or
different defaults.

Practical fixes in the napari Empanada panel:
- Set **Tile size** to a non-zero value so the image is processed in patches.
  Start with `512` or `1024` and increase only if GPU memory allows.
- Disable **Batch mode** unless you are intentionally processing many slices.
- Downsample or crop large images before inference (smaller inputs reduce VRAM).
- If GPU memory is limited, switch to CPU or the **quantized model** (CPU-only).

Optional environment help:
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` can reduce fragmentation and
  make large allocations more reliable.
