# Fashion-MNIST ANN & QuickDraw CNN (ONNX Desktop App)

End-to-end deep learning pipeline for clothing classification: from training **ANN / CNN models** on Fashion-MNIST (and Quick, Draw! sketches), to exporting optimized **ONNX** models, to real-time desktop inference in **CustomTkinter**.

> **Live Web Demo (TensorFlow.js):** [nguyenngocbaouyen2703-del.github.io/clothing-app](https://nguyenngocbaouyen2703-del.github.io/clothing-app/) (source: [`clothing-app`](https://github.com/nguyenngocbaouyen2703-del/clothing-app))

## Highlights

- **ANN & CNN Training (`fashion_mnist_ann_cnn.ipynb`):** Trains a baseline ANN on Fashion-MNIST (**88.70%** test accuracy) and a CNN model, then converts the model to ONNX (`tf2onnx`, opset 13).
- **Quick, Draw! × Fashion-MNIST CNN (`ann_mnist/quickdraw_fashion_train.ipynb`):** Combines hand-drawn sketches from Google Quick, Draw! with Fashion-MNIST using `SeparableConv2D` layers for much better freehand drawing generalization, exported to `fashion_mnist_cnn.onnx`.
- **Desktop Drawing App (`ann_mnist/app_draw_fashion.py`):** Modern dark-theme GUI powered by `customtkinter` and `onnxruntime`:
  - Confidence bar chart across all 10 Fashion-MNIST classes
  - Undo / Redo (`Ctrl+Z` / `Ctrl+Y`), eraser tool, brush size slider
  - PNG canvas export, debounced ONNX prediction, and Catmull-Rom stroke smoothing

## Repository Structure

```text
ANN-fashion/
├── fashion_mnist_ann_cnn.ipynb        # Baseline ANN (88.70% acc) + CNN + ONNX export
├── ann_mnist/
│   ├── app_draw_fashion.py            # CustomTkinter + ONNX Runtime drawing app
│   ├── quickdraw_fashion_train.ipynb  # Quick, Draw! x Fashion-MNIST CNN training
│   ├── fashion_mnist_ann.onnx         # Exported ANN ONNX model
│   ├── fashion_mnist_cnn.onnx         # Exported CNN ONNX model
│   └── requirements.txt               # Python dependencies for desktop app
└── README.md
```

## Run the Desktop App Locally

```bash
cd ann_mnist
pip install -r requirements.txt
python app_draw_fashion.py
```

## Related Repositories

- [`clothing-app`](https://github.com/nguyenngocbaouyen2703-del/clothing-app) — Browser-based TensorFlow.js web version
- [`Face-Recognition-`](https://github.com/nguyenngocbaouyen2703-del/Face-Recognition-) — Multi-class CNN face recognition notebook (moved from this repo)

## Author

**Nguyen Ngoc Bao Uyen** — Robotics & AI Student, CTD – UEH