# Quantized CNN for ECG classification on a Jetson Orin Nano Super

Code for the Electronics Letters manuscript "Quantized CNN for ECG Classification on Resource-Constrained Edge Devices".

## Layout

| Folder | Runs on | Purpose |
|---|---|---|
| `common/` | PC | AAMI mapping, patient-wise splits, CNN model, training/evaluation |
| `waveform/` | PC | Beat segmentation (0.7 s window, 128 Hz) and RR features (90 × 4 input) |
| `tuning/` | PC | Learning-rate / augmentation selection on the validation records |
| `jetson/export_data.py` | PC | Writes the train/validation/test tensors for the Jetson |
| `jetson/pkg/` | Jetson | Training, ONNX export, TensorRT FP32/FP16/INT8 build and calibration, trtexec and PyTorch benchmarks, tegrastats logging |
| `jetson/analyze_jetson.py` | PC | Tables and figures from the Jetson results |

## Steps

1. Download MITDB and SVDB from PhysioNet into `physionet/mitdb` and `physionet/svdb`, for example with `wfdb.dl_database("mitdb", "physionet/mitdb")`.
2. `python waveform/preprocess_waveform.py`
3. `python tuning/tune.py` (optional; the selected settings are in `jetson/pkg/hp.json`)
4. `python jetson/export_data.py`
5. Copy `jetson/pkg/` to the Jetson and run `bash run_all.sh`. The script expects a PyTorch environment in `~/jp6` and a TensorRT/PyCUDA environment in `~/el_trt`.
6. Copy `jetson/pkg/results/` back to `jetson/results_jetson/` and run `python jetson/analyze_jetson.py`.

## Environment

- PC: Python 3.10, PyTorch, NumPy < 2, SciPy, scikit-learn, pandas, wfdb, onnx
- Jetson: JetPack 6.2.1, TensorRT 10.3, PyTorch 2.5, PyCUDA
