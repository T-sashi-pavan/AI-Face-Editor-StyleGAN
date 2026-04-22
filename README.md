# 🎨 E4E Face Encoder - Complete Colab Guide

> **Encoding in Style** - Real-Time Face Inversion and Editing using StyleGAN2  
> Official Paper: https://arxiv.org/abs/2102.02766

---

## 📋 Table of Contents
- [Quick Start (Colab)](#quick-start-colab)
- [Setup & Installation](#setup--installation)
- [Training](#training)
- [Testing & Inference](#testing--inference)
- [Features](#features)
- [Pretrained Models](#pretrained-models)

---

## 🚀 Quick Start (Colab)

### Step 1: Open Notebook in Google Colab
Click the badge to open in Colab:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](http://colab.research.google.com/github/omertov/encoder4editing/blob/main/notebooks/inference_playground.ipynb)

Or manually:
1. Go to [Google Colab](https://colab.research.google.com)
2. File → Open Notebook → GitHub
3. Search: `omertov/encoder4editing`
4. Select `notebooks/inference_playground.ipynb`

![Colab Setup](github_media/Screenshot%202026-04-21%20181331.png)

---

## 💻 Setup & Installation

### Prerequisites
- Google Account (for Colab)
- Web browser
- Images to test (JPG/PNG)

### On Google Colab

#### 1️⃣ **Enable GPU** (CRITICAL)

Before running any code, enable GPU:

```
Runtime → Change runtime type → GPU (T4 or V100)
```

![GPU Setup](github_media/Screenshot%202026-04-22%20165141.png)

#### 2️⃣ **Run Cell 1: Install Dependencies**

Run the first notebook cell to install PyTorch and dependencies:

```python
# This installs:
# - PyTorch with CUDA support
# - dlib for face detection
# - ninja for compilation
# - Clones the repository (if needed)
```

**Expected output:** `Done installing. NOW RESTART THE RUNTIME, then run the next cell.`

#### 3️⃣ **Restart Runtime**

After installation:
```
Runtime → Restart runtime
```

Wait for Python to restart (check for "●" status icon).

#### 4️⃣ **Run Cell 2: Verify Imports**

Verify PyTorch and GPU are working:

```python
import torch
print("Torch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
```

**Expected output:**
```
Torch version: 2.0.x+cu121
CUDA available: True
GPU: Tesla T4 (or V100)
```

---

## 🎯 Features & Workflow

### Interactive Web Interface

The notebook includes an interactive widget-based interface:

![Web Interface](github_media/Screenshot%202026-04-22%20165206.png)

**Controls:**
- 🖼️ **Model Selector** - Choose domain (FFHQ faces, Cars, Horses, Churches)
- 📤 **File Upload** - Upload your image
- ✏️ **Edit Type** - Age, Smile, Pose adjustments
- 🎚️ **Strength Slider** - Control edit intensity (-20 to +20)
- ▶️ **Run Inference** - Process image
- 💾 **Save Result** - Export edited image

### Available Edits

**InterFaceGAN (Face Editing):**
- Age (make younger/older)
- Smile (neutral to big smile)
- Pose (head rotation)

**GANSpace (Fine-tuning):**
- Eye openness
- Smile intensity
- Beard trimming
- Hair color

---

## 📊 Training on Custom Data

### Prepare Dataset

1. Create folder with face images:
```
encoder4editing/
├── my_dataset/
│   ├── face1.jpg
│   ├── face2.jpg
│   ├── face3.jpg
│   └── ... (50+ images recommended)
```

2. In Colab, upload your dataset:
   - Left sidebar → Files → Upload folder

### Training Script

Run training in a Colab cell:

```python
import subprocess

# Train on custom dataset
subprocess.run([
    'python', 'scripts/train.py',
    '--data_path', 'my_dataset',
    '--num_epochs', '100',
    '--batch_size', '4',
    '--learning_rate', '0.0001',
    '--checkpoint_path', 'checkpoints'
], cwd='/content/encoder4editing')
```

**Parameters:**
| Parameter | Value | Description |
|-----------|-------|-------------|
| `--data_path` | `my_dataset` | Folder with training images |
| `--num_epochs` | `100` | Training passes (increase for better quality) |
| `--batch_size` | `4` | Images per batch (4-8 for GPU) |
| `--learning_rate` | `0.0001` | How fast model learns |
| `--checkpoint_path` | `checkpoints` | Where to save trained model |

**Training time:** ~2-4 hours on T4 GPU for 100 epochs

**Output:** Checkpoints saved every 10 epochs in `checkpoints/` folder

---

## 🧪 Testing & Accuracy

### Test on Custom Images

After training, evaluate quality:

```python
import subprocess

# Test trained model
subprocess.run([
    'python', 'scripts/test_accuracy.py',
    '--model', 'checkpoints/model_final.pt',
    '--images', 'my_dataset',
    '--output_dir', 'results'
], cwd='/content/encoder4editing')
```

### Metrics Explained

**MSE (Mean Squared Error)** - Lower is better
- < 0.01: Excellent reconstruction
- 0.01-0.05: Good quality
- > 0.05: May need more training

**SSIM (Structural Similarity)** - Higher is better
- > 0.85: High quality ✅
- 0.75-0.85: Moderate quality ⚠️
- < 0.75: Needs improvement ❌

**Inference Time** - How fast encoding runs
- T4 GPU: ~0.5-1.5 seconds per image
- V100 GPU: ~0.2-0.5 seconds per image

---

## 🎨 Pretrained Models

All models are automatically downloaded by the notebook.

| Model | Domain | Size | Usage |
|-------|--------|------|-------|
| [e4e_ffhq_encode.pt](https://drive.google.com/file/d/1cUv_reLE6k3604or78EranS7XzuVMWeO/view) | Human Faces | 1.1 GB | Portrait editing |
| [e4e_cars_encode.pt](https://drive.google.com/file/d/17faPqBce2m1AQeLCLHUVXaDfxMRU2QcV/view) | Cars | 1.1 GB | Vehicle editing |
| [e4e_horse_encode.pt](https://drive.google.com/file/d/1TkLLnuX86B_BMo2ocYD0kX9kWh53rUVX/view) | Horses | 1.1 GB | Animal editing |
| [e4e_church_encode.pt](https://drive.google.com/file/d/1-L0ZdnQLwtdy6-A_Ccgq5uNJGTqE7qBa/view) | Churches | 1.1 GB | Architecture editing |

---

## 📝 Step-by-Step Colab Workflow

### Inference Only (5 minutes)

1. ✅ Open notebook in Colab
2. ✅ Enable GPU
3. ✅ Run Cell 1 (Install)
4. ✅ Restart runtime
5. ✅ Run Cells 2-4 (Setup)
6. ✅ Run Cell 5 (Web Interface)
7. ✅ Upload image and run inference

### Train Custom Model (3-4 hours)

1. ✅ Complete inference setup (steps 1-6 above)
2. ✅ Prepare dataset (50+ face images)
3. ✅ Upload dataset to Colab
4. ✅ Run training script in notebook cell
5. ✅ Monitor training progress
6. ✅ Test accuracy on validation set
7. ✅ Save best model checkpoint

---

## 🖼️ Gallery

### Face Editing Results

![Face Editing Age](github_media/Screenshot%202026-04-22%20165221.png)

![Face Editing Pose](github_media/Screenshot%202026-04-22%20165239.png)

![Face Editing Effects](github_media/Screenshot%202026-04-22%20165312.png)

### Side-by-Side Comparisons

![Input vs Output](github_media/Screenshot%202026-04-22%20165324.png)

---

## ⚡ Performance Tips

**For Better Results:**
- Use high-quality face images (256x256+)
- Train for at least 100 epochs
- Use 50+ images in dataset
- Use identity loss + LPIPS for better quality
- GPU: T4 (~2-4 hrs) or V100 (~30-60 mins)

**Speed Up Training:**
- Reduce epochs: `--num_epochs 50`
- Increase batch size: `--batch_size 8` (if GPU allows)
- Lower resolution: `--image_size 192`

**Debug Issues:**
- No GPU? Check: Runtime → Change runtime type
- Out of memory? Reduce batch size to 2
- Slow training? Check GPU status: `!nvidia-smi`

---

## 📚 Citation

```bibtex
@article{tov2021designing,
  title={Designing an Encoder for StyleGAN Image Manipulation},
  author={Tov, Omer and Alaluf, Yuval and Nitzan, Yotam and Patashnik, Or and Cohen-Or, Daniel},
  journal={arXiv preprint arXiv:2102.02766},
  year={2021}
}
```

---

## 📄 License

This code is provided as-is for research purposes. See LICENSE file for details.

---

## 🔗 Links

- **Paper**: https://arxiv.org/abs/2102.02766
- **GitHub**: https://github.com/omertov/encoder4editing
- **Colab Notebook**: Open in Colab badge above
- **Project Page**: https://editinginstyle.github.io/

---

**Questions?** Check the notebook cells for detailed comments and troubleshooting.
