# Real-time 3D Human Pose Estimation

A complete deep learning project for real-time 3D human pose estimation using 2D-to-3D pose lifting. This project combines pretrained 2D pose detectors (MoveNet/BlazePose) with custom 3D lifting networks trained on Human3.6M or MPI-INF-3DHP datasets.

## Features

- **Real-time inference** using webcam with 2D pose detection + 3D lifting
- **Multiple 2D detectors** support (MoveNet, BlazePose)  
- **Martinez-style 3D lifting** network with residual connections
- **Complete training pipeline** with data preprocessing and evaluation
- **Live 3D visualization** using matplotlib
- **Configurable architecture** and hyperparameters

## Demo

![3D Pose Demo](docs/demo_screenshot.png)

The system performs real-time 2D pose detection and lifts the poses to 3D space, displaying both 2D skeleton overlay and interactive 3D visualization.

## Project Structure

```
pose-estimation-3d/
├── README.md                   # Project documentation
├── requirements.txt            # Python dependencies
├── setup.py                   # Package installation
│
├── config/                    # Configuration files
│   ├── model_config.json     # Model and training config
│   └── dataset_config.yaml   # Dataset-specific configs
│
├── scripts/                   # Setup and utility scripts
│   ├── download_data.py      # Dataset download helper
│   └── extract_human36m.py   # Human3.6M extraction
│
├── data/                     # Raw datasets (create after download)
│   ├── human36m/            # Human3.6M dataset
│   └── mpi_inf_3dhp/        # MPI-INF-3DHP dataset
│
├── processed_data/           # Preprocessed datasets
│   ├── train_data.pkl       # Training set
│   ├── val_data.pkl         # Validation set
│   ├── test_data.pkl        # Test set
│   └── dataset_stats.json   # Normalization statistics
│
├── checkpoints/              # Model checkpoints
│   ├── best_model.pth       # Best model weights
│   └── latest_checkpoint.pth # Latest training checkpoint
│
├── logs/                     # Training logs and metrics
│   └── training_log.txt     # Training progress log
│
├── results/                  # Evaluation results
│   ├── predictions/         # Model predictions
│   └── visualizations/      # Result visualizations
│
├── docs/                     # Documentation and images
│   └── demo_screenshot.png  # Demo screenshot
│
└── Core Python Files:
    ├── data_preprocessing.py  # Dataset preprocessing
    ├── model.py              # 3D lifting model architectures  
    ├── train.py              # Training script
    ├── evaluate.py           # Evaluation script
    ├── demo.py               # Real-time demo
    └── utils.py              # Helper functions
```

## Installation

### 1. Clone Repository
```bash
git clone https://github.com/yourusername/pose-estimation-3d.git
cd pose-estimation-3d
```

### 2. Create Environment
```bash
# Using conda (recommended)
conda create -n pose3d python=3.9
conda activate pose3d

# Or using venv
python -m venv pose3d
source pose3d/bin/activate  # Linux/Mac
# pose3d\Scripts\activate   # Windows
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt

# Or install in development mode
pip install -e .
```

## Dataset Setup

### Option 1: Human3.6M (Recommended)

Human3.6M is the standard benchmark but requires manual download due to licensing.

```bash
# 1. Setup directory structure
python scripts/download_data.py --dataset human36m

# 2. Manual download:
# - Visit: http://vision.imar.ro/human3.6m/
# - Create account and accept license
# - Download pose files for subjects S1, S5, S6, S7, S8, S9, S11
# - Download both D2_Positions (2D) and D3_Positions (3D) for each subject
# - Place all .tgz files in data/human36m/

# 3. Extract downloaded files  
python scripts/extract_human36m.py

# 4. Preprocess dataset
python data_preprocessing.py --dataset human36m
```

### Option 2: MPI-INF-3DHP (Free Alternative)

```bash
# Setup MPI-INF-3DHP dataset
python scripts/download_data.py --dataset mpi_inf_3dhp

# Follow instructions to download from:
# https://vcai.mpi-inf.mpg.de/3dhp-dataset/

# Preprocess
python data_preprocessing.py --dataset mpi_inf_3dhp
```

## Training

### Quick Start Training
```bash
# Train with default settings
python train.py

# Train with custom config
python train.py --config config/model_config.json --epochs 100 --batch_size 64
```

### Training Options
```bash
python train.py --help

# Key arguments:
--config CONFIG_FILE        # Model configuration JSON
--epochs EPOCHS             # Number of training epochs
--batch_size BATCH_SIZE     # Training batch size  
--lr LEARNING_RATE          # Initial learning rate
--device DEVICE             # cuda/cpu
--checkpoint PATH           # Resume from checkpoint
--save_every N              # Save checkpoint every N epochs
```

### Monitor Training
Training progress is logged to `logs/training_log.txt` and console:

```
Epoch 1/100:
Train Loss: 45.234 | Val Loss: 52.123 | Val MPJPE: 85.45mm
Best model saved! (Val MPJPE: 85.45mm)

Epoch 2/100: 
Train Loss: 42.156 | Val Loss: 49.234 | Val MPJPE: 82.34mm
Best model saved! (Val MPJPE: 82.34mm)
...
```

## Evaluation

```bash
# Evaluate trained model
python evaluate.py --model checkpoints/best_model.pth

# Evaluate with visualization
python evaluate.py --model checkpoints/best_model.pth --visualize

# Evaluate specific test set
python evaluate.py --model checkpoints/best_model.pth --test_data processed_data/test_data.pkl
```

## Real-time Demo

### Webcam Demo
```bash
# Basic demo with 3D visualization
python demo.py --model checkpoints/best_model.pth

# Demo without 3D viz (faster)
python demo.py --model checkpoints/best_model.pth --no-3d

# Use different camera
python demo.py --model checkpoints/best_model.pth --camera 1

# Save output video
python demo.py --model checkpoints/best_model.pth --save-video
```

### Demo Controls
- **Q**: Quit demo
- **S**: Save screenshot  
- **R**: Reset 3D view angle

### Without Trained Model
The demo can run with randomly initialized weights for testing:
```bash
# Demo will work but predictions won't be meaningful
python demo.py --model checkpoints/dummy_model.pth
```

## Configuration

### Model Configuration (`config/model_config.json`)
```json
{
  "model_type": "martinez",
  "num_joints_2d": 17,
  "num_joints_3d": 17,
  "hidden_dim": 1024,
  "num_blocks": 4,
  "use_bn": true,
  "dropout": 0.25,
  "activation": "relu",
  
  "training": {
    "batch_size": 64,
    "learning_rate": 0.001,
    "num_epochs": 100,
    "weight_decay": 0.0001,
    "lr_scheduler": "step",
    "early_stopping_patience": 15
  }
}
```

### Modify Architecture
Edit `config/model_config.json` to experiment with:
- **hidden_dim**: Network width (512, 1024, 2048)
- **num_blocks**: Network depth (2, 4, 8)  
- **dropout**: Regularization (0.0 - 0.5)
- **activation**: relu, leaky_relu, elu

## Model Architecture

The project implements a Martinez-style 3D pose lifting network:

```python
Input: 2D keypoints (34,) -> [x1,y1, x2,y2, ..., x17,y17]
├── Linear(34, 1024)
├── ResBlock(1024) x4
│   ├── Linear(1024, 1024)  
│   ├── BatchNorm + ReLU + Dropout
│   ├── Linear(1024, 1024)
│   └── Residual Connection
├── Linear(1024, 51) -> [x1,y1,z1, ..., x17,y17,z17]
Output: 3D keypoints (51,)
```

## Results

### Expected Performance (Human3.6M)
- **MPJPE**: ~50-60mm (after proper training)
- **PA-MPJPE**: ~40-50mm  
- **Real-time**: 30+ FPS on GPU, 10-15 FPS on CPU

### Evaluation Metrics
- **MPJPE**: Mean Per Joint Position Error (mm)
- **PA-MPJPE**: Procrustes-Aligned MPJPE (removes global alignment)
- **PCK**: Percentage of Correct Keypoints at various thresholds

## Troubleshooting

### Common Issues

**1. CUDA Out of Memory**
```bash
# Reduce batch size
python train.py --batch_size 32

# Use CPU
python train.py --device cpu
```

**2. Dataset Not Found**
```bash
# Check dataset extraction
python scripts/extract_human36m.py --verify

# Rerun preprocessing  
python data_preprocessing.py --dataset human36m
```

**3. Camera Not Working**
```bash
# Try different camera ID
python demo.py --camera 0  # or 1, 2, etc.

# Disable 3D visualization
python demo.py --no-3d
```

**4. Model File Not Found**
```bash
# Check if model exists
ls checkpoints/

# Train a model first
python train.py --epochs 10
```

### Performance Tips

**Training Faster:**
- Use GPU: `--device cuda`
- Increase batch size: `--batch_size 128`
- Reduce validation frequency
- Use mixed precision training

**Demo Faster:**
- Disable 3D viz: `--no-3d`  
- Lower camera resolution
- Use CPU for 2D detection, GPU for 3D lifting

## Extensions

### Add New 2D Detector
1. Implement detector class in `demo.py`
2. Add preprocessing pipeline
3. Handle keypoint format conversion

### Add New 3D Model
1. Implement model in `model.py`
2. Update `create_model()` function
3. Modify config file

### Temporal Modeling
- Extend model to use sequence of frames
- Add LSTM/Transformer layers
- Modify data preprocessing for sequences

## Contributing

1. Fork the repository
2. Create feature branch (`git checkout -b feature/new-feature`)
3. Commit changes (`git commit -am 'Add new feature'`)
4. Push to branch (`git push origin feature/new-feature`)
5. Create Pull Request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Citation

If you use this code in your research, please cite:

```bibtex
@inproceedings{martinez2017simple,
  title={A simple yet effective baseline for 3d human pose estimation},
  author={Martinez, Julieta and Hossain, Rayat and Romero, Javier and Little, James J},
  booktitle={Proceedings of the IEEE international conference on computer vision},
  pages={2640--2649},
  year={2017}
}
```

## Acknowledgments

- [Human3.6M Dataset](http://vision.imar.ro/human3.6m/)
- [MPI-INF-3DHP Dataset](https://vcai.mpi-inf.mpg.de/3dhp-dataset/)
- [MoveNet](https://blog.tensorflow.org/2021/05/next-generation-pose-detection-with-movenet-and-tensorflowjs.html)
- Original Martinez et al. 3D pose lifting paper

## Contact

For questions or issues, please:
1. Check existing [GitHub Issues](https://github.com/yourusername/pose-estimation-3d/issues)
2. Create new issue with detailed description
3. Email: your.email@example.com






