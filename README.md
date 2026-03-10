# ARU-Net

Minimal ARU-Net repository with standalone scripts for data generation, training, and evaluation.

![ARU-Net architecture](assets/ARU-Net.png)

## Structure

```text
ARU-Net/
  assets/
    ARU-Net.png
  src/
    __init__.py
    layers.py
    model.py
    dataset.py
    playgen.py
  data/
    sample.h5
  outputs/
    evaluation/
  weights/
    baseline_best_model.pth
    freeze_best_model.pth
    lora_best_model.pth
    pretrained_best_model.pth
    turbopark_best_model.pth
  train.py
  evaluate.py
  generate_data.py
  example.py
```

## Files

- `src/layers.py`
- `src/model.py`
- `src/dataset.py`
- `src/playgen.py`
- `train.py`
- `evaluate.py`
- `generate_data.py`
- `example.py`

## Install

```bash
cd Wind-Farm-ARU-Net
pip install -r requirements.txt
```

## Quick Check

```bash
python example.py
```

## Data Generation

Edit the variables at the top of `generate_data.py`, then run:

```bash
python generate_data.py
```

The bundled standalone generator uses a vendored `PLayGen`-style layout sampler and defaults to:

- wind speed in `4-25 m/s`
- turbulence intensity in `3-25%`
- turbine spacing in `3D-10D`

This creates:

```text
data/sample.h5
```

## Training

Edit the variables at the top of `train.py`, then run:

```bash
python train.py
```

This uses the bundled sample dataset in `data/sample.h5` and saves the best checkpoint to `weights/best_model.pth`.

## Evaluation

The bundled sample dataset was generated with TurboPark on `PLayGen`-style layouts, so `evaluate.py` defaults to `weights/turbopark_best_model.pth`.

```bash
python evaluate.py
```

This writes plots to `outputs/evaluation/`.
