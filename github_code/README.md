# MVMNet: Pretrained Model Evaluation

This repository provides the Python source code for evaluating pretrained MVMNet on the supplied 80-sample test set, including point cloud registration, segmentation, and muck volume estimation.

The model architecture, forward pass, data processing, and evaluation calculations are available in `src/` and `scripts/`. `run_test.py` is a convenience entry point that calls these scripts; inference runs locally using the supplied checkpoint. This release supports pretrained-model testing and evaluation. It does not include a training entry point; `training_config.txt` records the training settings for reference.

## 1. Prepare the code, test data, and weights

Extract the code archive. The extracted `github_code/` folder is the repository directory used below.

Download the accompanying test data and pretrained weights from [Figshare](https://figshare.com/s/47344610f1b0a48e5db3). Extract the downloaded archive(s), including any nested archives, and arrange the files as follows. The data directory may be inside `github_code/` or next to it:

```text
project/
|-- github_code/
|   |-- README.md
|   |-- requirements.txt
|   |-- run_test.py
|   |-- training_config.txt
|   |-- scripts/
|   `-- src/
`-- data_and_weights/
    |-- manifest.jsonl
    |-- samples/
    |-- splits/
    |   `-- test.txt
    `-- weights/
        `-- best.pt
```

The extracted folder may have a versioned name such as `data_and_weights-v3`. Either rename it to `data_and_weights` for automatic discovery or pass its actual path with `--data-dir` on every command.

Preserve the relative sample paths recorded in `manifest.jsonl`. The test split contains sample IDs 1 through 80 in numeric order. Each sample contains empty and loaded (`full`) point clouds from three views (`target`, `aux1`, and `aux2`), together with reference labels and volume metadata.

The program automatically looks for `data_and_weights/` inside the repository first, then in its parent directory. For another location, add `--data-dir "/absolute/path/to/data_and_weights"` to each command below. This path must point to the extracted directory containing `manifest.jsonl`, not to `samples/` or an archive file.

## 2. Install dependencies

Use Python 3.11.7 (the version used for the Windows GPU verification). Open a terminal in the repository directory:

```bash
cd "/path/to/github_code"
```

A separate virtual environment is recommended:

```bash
python -m venv .venv
```

Activate it with the command for your operating system:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# Linux / macOS
source .venv/bin/activate
```

If PowerShell blocks activation, activation can be skipped: replace `python` in the Windows commands below with `.\.venv\Scripts\python.exe`.

Install ONE of the following PyTorch builds, then install the remaining dependencies. The pinned environment is PyTorch 2.3.0, NumPy 1.24.0, and SciPy 1.10.1.

For an NVIDIA GPU with a driver compatible with the CUDA 12.1 PyTorch build:

```bash
python -m pip install torch==2.3.0 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

For CPU execution on Windows or Linux:

```bash
python -m pip install torch==2.3.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

For CPU execution on macOS:

```bash
python -m pip install torch==2.3.0
python -m pip install -r requirements.txt
```

Keep the specified versions when reproducing this evaluation. No package installation of the repository itself is needed; keep `src/` and `scripts/` alongside `run_test.py`.

## 3. Run the test

Run all commands from the repository directory with the environment activated.

First, verify the checkpoint is present and check all 80 samples, required file paths, and metadata:

```bash
python run_test.py --check-data
```

A successful check prints `OK: 80 samples, ... checkpoint present.` This checks file presence and metadata; it does not load the checkpoint or run inference.

Next, run one sample through both evaluation stages:

```bash
python run_test.py --smoke --device cuda:0
```

Finally, evaluate all 80 test samples:

```bash
python run_test.py --device cuda:0
```

For CPU execution, replace `--device cuda:0` with `--device cpu` in either inference command. CPU execution may be slow; no runtime benchmark is supplied.

For example, with data stored elsewhere:

```bash
python run_test.py --data-dir "/absolute/path/to/data_and_weights" --check-data
python run_test.py --data-dir "/absolute/path/to/data_and_weights" --smoke --device cpu
python run_test.py --data-dir "/absolute/path/to/data_and_weights" --device cpu
```

Optional content check:

```bash
python run_test.py --check-content
```

This includes the structural checks and detects identical XYZ point clouds across samples for the same state and view, independently of point order. It does not run inference.

## 4. Outputs and successful completion

Successful inference completes both evaluation scripts and prints `Completed:` followed by the output directory. Default full-test outputs are:

```text
github_code/results/full80/
|-- segmentation/
|   `-- test/
|       |-- summary.json
|       `-- per_sample_metrics.csv
`-- volume/
    |-- volume_summary.json
    `-- volume_per_sample.csv
```

The segmentation files contain registration and segmentation metrics. The volume files contain predicted and reference volumes in cubic metres, per-sample errors, and aggregate error statistics. For the supplied full test set, `volume_summary.json` should report `sample_count` as 80; the smoke test evaluates one sample.

Smoke-test outputs are saved under `results/smoke/`. The smoke test also creates `results/smoke_input/` for its temporary manifest and split. To choose a different result directory:

```bash
python run_test.py --device cuda:0 --output-dir results/custom_test
```

## 5. Source code locations and common issues

- `run_test.py`: data validation and execution of the two evaluation stages.
- `src/pointmatch/fusion_model.py`: MVMNet architecture, forward computation, and loss calculations.
- `src/pointmatch/model.py`: point feature extraction components.
- `src/pointmatch/fusion_data.py`: test-data loading and preprocessing.
- `scripts/evaluate_multiview_fusion_registration_segmentation.py`: checkpoint loading and registration/segmentation evaluation.
- `scripts/evaluate_multiview_volume_error.py`: volume prediction and error evaluation.

If a file is missing, check extraction and pass the correct `--data-dir`. The existing missing-file error in `run_test.py` mentions an older Baidu download address; use the Figshare link in Section 1 for this release. If CUDA is unavailable, install the CPU build and explicitly use `--device cpu`; the entry point defaults to `cuda:0`.

## 6. Execution verification

On 4 December 2026, data validation, the one-sample smoke test, and the full 80-sample evaluation completed successfully on Windows with Python 3.11.7, PyTorch 2.3.0 (CUDA 12.1), NumPy 1.24.0, SciPy 1.10.1, and an NVIDIA GeForce RTX 4090. Both per-sample output CSV files contained 80 unique sample IDs. The full test reported segmentation accuracy of 98.8860%, mean IoU of 96.3756%, volume MAE of 0.268578 m3, and mean absolute relative volume error of 1.47%. 
