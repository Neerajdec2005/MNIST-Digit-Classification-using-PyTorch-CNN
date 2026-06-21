# MNIST Digit Classification using PyTorch CNN

A simple and efficient Convolutional Neural Network (CNN) built with PyTorch to classify handwritten digits from the MNIST dataset. The project includes a complete pipeline for data loading, training with dropout regularization, and live epoch-by-epoch evaluation.

The changes observed were significant when used dropout, without it model got a loss of 0% which is over-fitting, so dropout handled the problem arose.

## Project Structure

```text
├── config.yaml          # Hyperparameters and dataset path configurations
├── train.ipynb          # Jupyter Notebook containing the training and evaluation loop
├── cnn_model_digits.pth # Saved model weights
└── utils/
    ├── dataset.py       # Custom Kaggle MNIST dataset loader
    └── model.py         # SimpleCNN architecture definition with Dropout
```

## Dataset

This project uses the classic MNIST dataset consisting of:

- **60,000 training images**
- **10,000 testing images**
- Handwritten digits **(0–9)**
- Images stored in `.idx` byte file format

## Configuration (`config.yaml`)

The model configurations are managed via a YAML file to keep the code clean and reusable.

```yaml
paths:
  base_path: '/kaggle/input/datasets/hojjatk/mnist-dataset'

hyperparameters:
  learning_rate: 0.0003
  batch_size: 512
  epochs: 100
```

## Model Architecture

The `SimpleCNN` network consists of:

1. **Convolutional Layer 1**
   - Input channels: 1
   - Output channels: 64
   - Kernel size: 3×3
   - ReLU activation

2. **Max Pooling Layer**
   - Window size: 2×2

3. **Convolutional Layer 2**
   - Input channels: 64
   - Output channels: 128
   - Kernel size: 3×3
   - ReLU activation

4. **Dropout2D (50%)**
   - Applied to feature maps for regularization

5. **Fully Connected Layer 1**
   - 128 hidden units
   - ReLU activation

6. **Dropout (50%)**
   - Applied to dense layers to reduce overfitting

7. **Fully Connected Layer 2**
   - 10 output units
   - Corresponding to digit classes (0–9)

## Performance

The network is trained for **100 epochs** using:

- **Optimizer:** Adam
- **Loss Function:** Cross-Entropy Loss

### Results

| Metric | Value |
|----------|--------|
| Final Training Loss | ~0.0106 |
| Final Evaluation Accuracy | ~99.42% |

## How to Run

1. Open `train.ipynb` in Kaggle or your local environment.
2. Ensure the dataset path in `config.yaml` matches your system.
3. Run all notebook cells sequentially.
4. Monitor training and validation accuracy after each epoch.
5. Save the trained model weights as:

```text
cnn_model_digits.pth
```

## Output

After training, the model achieves approximately **99.42% test accuracy** and stores the learned weights for future inference and deployment.

## Author
**Neeraj T**  
<img src="https://github.com/Neerajdec2005.png" alt="Neerajdec2005" width="48" style="vertical-align:middle; margin-right:8px;"/>
GitHub: Neerajdec2005