# Instructions for Code Reproducibility

Dear Reviewers,

Thank you for your time and effort in reviewing our work. To facilitate the reproduction of our experimental results while protecting our research continuity, we provide this implementation package.

### 1. Code Transparency & IP Protection
To protect the intellectual property of our core methodology (as the underlying framework is currently being extended for our other ongoing and unpublished research projects), the core architectural modules (`network`, `core_train`, and `core_test`) have been provided as compiled C-extensions (`.pyd` files).

To ensure full transparency in our experimental setup and evaluation process, we have kept the following modules as plain-text Python files for your inspection:
- `dataloader.py`: Data preprocessing and loading logic.
- `loss.py`: Implementation of the loss functions.
- `metric.py`: Calculation of evaluation metrics (ACC, NMI, ARI, PUR).


### 2. Environment Requirements (CRITICAL)
Because the core modules are compiled binaries, this code MUST be executed in the following environment to avoid 'ImportError':
- **Operating System**: Windows 64-bit (Windows 10 or 11).
- **Python Version**: Recommended Python 3.8.x.
- **Hardware**: A CUDA-enabled GPU is required.

### 3. How to Run
1. Ensure all dependencies are installed (torch, numpy, scipy, scikit-learn, cython).
2. To verify the training process, run:
   `python train.py --dataset Youtube`
3. To verify the testing/inference process using saved models, run:
   `python test.py --dataset Youtube`

*Note: You can modify hyperparameters (e.g., learning rate, batch size, epochs) directly in the 'train.py' file to observe their effects.*

---