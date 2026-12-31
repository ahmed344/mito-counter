# mito-counter
Count mitochondria in electron microscopy images.

## Papers using mito-counter

Giry, Abdelrahman et al. *Ultrastructural characterisation of extraocular myofibre
mitochondria reveals distinct morphological and spatial remodelling in
dystrophin-deficient rats*.

The [article code and commands](dmd_1x/article/README.md) cover the seven
paired Bayesian models, the two article tables and Figures 1–4 and S1–S5.
Use `python -B -m dmd_1x.article --help` in the project Dev Container.
The study data, saved draws and original artwork are supplied separately.

The [study guide](dmd_1x/README.md#reproduce-the-dmd-rat-tem-study) describes
the 498 micrographs and 11,033 eligible mitochondrial profiles. It maps the
quantitative panels to measurements, fitted group values and contrasts.

For the [general DMD workflow](dmd_1x/README.md#general-dmd-workflow), see the
[measurement pipeline](dmd_1x/pipeline/README.md), [tests](dmd_1x/tests/README.md)
and [visualizations](dmd_1x/visualizations/README.md).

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
