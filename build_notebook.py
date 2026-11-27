"""Package the source as a self-contained Kaggle notebook."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODULES = ("data_io.py", "models.py", "metrics.py", "run.py", "report.py")


def cell(kind, source):
    """Build one notebook cell; `kind` is 'code' or 'markdown' and `source` is a string."""
    item = {"cell_type": kind, "metadata": {}, "source": source.splitlines(keepends=True)}
    if kind == "code":
        item.update(execution_count=None, outputs=[])
    return item


def main():
    """Rebuild SAR_Slick_Lab.ipynb from the local modules and the Kaggle run cells."""
    cells = [
        cell("markdown", "# SAR Slick Lab\nFive-class oil-spill segmentation with a scratch U-Net and a "
             "pretrained DeepLabV3+.\n\n"
             "**Before running:** attach the `nabilsherif/oil-spill` dataset and select a GPU accelerator. "
             "Enable Internet so torchvision can fetch the ResNet-18 ImageNet weights. If the dataset is stored "
             "in this project, the setup cell also finds the local `dataset/` folder. The notebook trains four "
             "controlled runs and opens the official test split only after all validation-selected checkpoints "
             "are saved.\n\n"
             "| Run | Model | Approach |\n|---|---|---|\n"
             "| `unet-ce` | Scratch U-Net | Cross-entropy baseline |\n"
             "| `unet-balanced` | Scratch U-Net | Weighted CE + 0.5 Dice |\n"
             "| `deeplab-ce` | ImageNet ResNet-18 | Full fine-tuning, cross-entropy |\n"
             "| `deeplab-balanced` | ImageNet ResNet-18 | Full fine-tuning, weighted CE + 0.5 Dice |\n"),
        cell("code", """import os
import sys
from pathlib import Path

import torch
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", torch.cuda.get_device_name() if device == "cuda" else "CPU (use a GPU for the full run)")
# On Kaggle write to /kaggle/working; locally stay in the notebook folder.
kaggle_work = Path("/kaggle/working")
work = kaggle_work / "sar-slick-lab" if kaggle_work.is_dir() else Path.cwd()
work.mkdir(parents=True, exist_ok=True)
os.chdir(work)
# Prefer the attached Kaggle dataset, then the local dataset/ folder.
candidates = [
    Path("/kaggle/input/oil-spill"),
    Path("/kaggle/input/datasets/nabilsherif/oil-spill"),
    work / "dataset",
    work.parent / "dataset",
    Path.cwd() / "dataset",
]
dataset = next((path for path in candidates if path.is_dir()), None)
assert dataset is not None, "Attach the nabilsherif/oil-spill dataset or place it in dataset/."
print("Dataset:", dataset)"""),
    ]
    for name in MODULES:
        cells.append(cell("code", f"%%writefile {name}\n" + (ROOT / name).read_text(encoding="utf-8-sig")))
    cells.extend([
        cell("markdown", "## Verify the five-class output shape\nU-Net skips concatenate encoder detail with the "
             "upsampled decoder, so the five logits are produced on the same grid as the input."),
        cell("code", """from models import DeepLabV3Plus, UNet

x = torch.randn(1, 3, 256, 256)
for model in (UNet(), DeepLabV3Plus(pretrained=False)):
    model.eval()
    with torch.no_grad():
        logits = model(x)
    print(f"{type(model).__name__}: input {tuple(x.shape)} -> logits {tuple(logits.shape)}; "
          f"argmax mask {tuple(logits.argmax(dim=1).shape)}")"""),
        cell("markdown", "## Train all four configurations\nThe test split stays closed until every "
             "validation-selected checkpoint exists. Reusing `final/` resumes matching epochs; use a new folder "
             "after changing settings."),
        cell("code", """import subprocess
subprocess.run([sys.executable, "run.py", "--data", str(dataset), "--out", "final",
                "--device", device, "--epochs", "16", "--size", "256", "--batch", "4",
                "--workers", "2" if device == "cuda" else "0"], check=True)"""),
        cell("markdown", "## Inspect class imbalance and results\nThe report and evidence files appear under the "
             "notebook output directory. Check per-class IoU and the oil/look-alike confusion counts, not only "
             "pixel accuracy."),
        cell("code", """import importlib.util
import json
from IPython.display import Image, display

if importlib.util.find_spec("reportlab") is None:
    subprocess.run([sys.executable, "-m", "pip", "install", "reportlab>=4,<5"], check=True)
results = json.loads(Path("final/results.json").read_text())
audit = json.loads(Path("final/audit.json").read_text())
counts = audit["train"]["pixel_counts"]
for name, count in zip(audit["class_names"], counts):
    print(f"{name:12s} {count:12,d} {100 * count / sum(counts):6.2f}%")
print(json.dumps(results, indent=2))
display(Image(filename="final/dataset-preview.png"))
for row in results["experiments"]:
    print(row["experiment"])
    for filename in ["history.png", "confusion.png", "predictions.png"]:
        display(Image(filename=str(Path("final") / row["experiment"] / filename)))
subprocess.run([sys.executable, "report.py", "--run", "final",
                "--pdf", "SAR_Slick_Lab_Report.pdf"], check=True)
print("Report:", Path("SAR_Slick_Lab_Report.pdf").resolve())"""),
        cell("markdown", "## Team contributions\nReplace the placeholders before submission. The assignment "
             "requires 4–5 members and evidence that each member can explain their work.\n\n"
             "**Kaggle notebook link:** `<paste saved version URL>`  \n"
             "**Report:** generated as `SAR_Slick_Lab_Report.pdf` in the output directory.\n\n"
             "| Member | Contribution | Evidence |\n|---|---|---|\n"
             "| `<name 1>` | Data audit, mask decoding, preprocessing, split | `data_io.py`, `audit.json` |\n"
             "| `<name 2>` | U-Net and U-Net experiments | `models.py`, `unet-*` runs |\n"
             "| `<name 3>` | DeepLabV3+ and fine-tuning experiments | `models.py`, `deeplab-*` runs |\n"
             "| `<name 4>` | Losses, metrics, evaluation, report | `metrics.py`, `report.py`, `results.json` |\n"
             "| `<name 5>` | Kaggle orchestration and integration | `run.py`, saved notebook version |\n"),
    ])
    notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3",
                "language": "python", "name": "python3"}, "accelerator": "GPU"},
                "nbformat": 4, "nbformat_minor": 4}
    (ROOT / "SAR_Slick_Lab.ipynb").write_text(json.dumps(notebook, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
