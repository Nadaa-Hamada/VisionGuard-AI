# VisionGuard AI
### Robust AI-Powered Industrial PCB Defect Detection and Inspection

## 1. Project Overview

VisionGuard AI is an AI-powered industrial visual inspection system designed to detect defects in Printed Circuit Boards (PCBs).

The system uses Computer Vision and Deep Learning to automatically inspect PCB images, identify defective products, and improve inspection reliability through adversarial robustness techniques.

The project combines CNN-based defect detection, GAN-based synthetic data generation, adversarial attack evaluation, and adversarial defense.

## 2. Project Objectives

- Develop an AI model for PCB defect detection.
- Compare custom CNN and Transfer Learning approaches.
- Improve defect detection using GAN-generated synthetic images.
- Evaluate model vulnerabilities against adversarial attacks.
- Implement adversarial training to improve model robustness.
- Develop a user-friendly inspection application.

## 3. Project Architecture

The project consists of four main phases:

### Phase 1: CNN and Transfer Learning
- Dataset preparation and preprocessing.
- Custom CNN implementation.
- ResNet18 / ResNet50 Transfer Learning.
- Model training and evaluation.

### Phase 2: GAN-Based Data Augmentation
- Implement GAN architecture.
- Generate synthetic PCB defect images.
- Evaluate generated images.
- Compare model performance with and without synthetic data.

### Phase 3: Adversarial Attack Evaluation
- Implement FGSM attacks.
- Implement PGD attacks.
- Generate adversarial examples.
- Evaluate model robustness.

### Phase 4: Adversarial Defense
- Implement adversarial training.
- Retrain the model using adversarial examples.
- Evaluate clean and adversarial performance.
- Compare original and defended models.

### Optional Phase 5: Reinforcement Learning
-Implemented a DQN agent for adaptive PCB inspection.

-Reused the frozen defended CNN from Phase 4.

-Divided each PCB image into a 3×3 grid (9 tiles).

-Limited inspection to a maximum of 5 tiles per image.

-Enabled the agent to choose between Inspect, PASS, FAIL, and REFER actions.

-Designed a reward function to encourage accurate decisions and penalize false acceptance.

-Compared DQN performance against Full-Image CNN, Random, Fixed, and Heuristic inspection strategies.

-Evaluated defect detection performance and inspection cost.

## 4. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| PyTorch | Deep Learning |
| Torchvision | CNN architectures |
| OpenCV | Image processing |
| NumPy | Numerical operations |
| Pandas | Dataset analysis |
| Matplotlib | Visualization |
| Scikit-learn | Model evaluation |
| FastAPI | Backend API |
| Streamlit | User interface |
| Git & GitHub | Version control |
| Docker | Deployment |

## 5. Repository Structure

```text
VisionGuard-AI/
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── synthetic/
│
├── notebooks/
│
├── src/
│   ├── data/
│   ├── models/
│   ├── training/
│   ├── evaluation/
│   ├── attacks/
│   ├── defense/
│   └── inference/
│
├── gan/
│
├── app/
│   ├── backend/
│   └── frontend/
│
├── tests/
├── experiments/
├── docs/
├── reports/
│
├── requirements.txt
├── config.yaml
└── README.md
```

## 6. Team Responsibilities

| Member | Responsibility |
|---|---|
| Member 1 | Dataset Preparation, Computer Vision and CNN |
| Member 2 | GAN and Synthetic Data Generation |
| Member 3 | Adversarial Attacks and Defense |
| Member 4 | Backend, Frontend and Application Integration |

All members will participate in testing, integration, documentation, and final evaluation.

## 7. Development Workflow

We use Git and GitHub for collaborative development.

- `main`: Stable project version.
- Feature branches: Individual development tasks.
- Pull Requests: Code review before merging.
- Issues: Task tracking and bug reporting.

## 8. Getting Started

### Clone the repository

```bash
git clone https://github.com/Nadaa-Hamada/VisionGuard-AI.git

cd VisionGuard-AI
```

### Create a virtual environment

```bash
python3 -m venv .venv

source .venv/bin/activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

These dependencies cover Phase 1. See [CPU setup and model access](docs/model_setup.md) for installation and verification.

## 9. Project Status

**Current Stage:** Phase 1 PCB1 baseline handoff.

See the [Phase 1 handoff](docs/phase1_handoff.md) and [validation report](reports/phase1/README.md). The independent test partition remains reserved.

**Current Stage:** Phase 2 GAN handoff.

See the [Phase 2 handoff](docs/phase2_handoff.md) and [validation report](reports/phase2/Phase2_Report.md). The independent test partition remains reserved.

**Current Stage:** Phase 3 & 4 Adversarial Attack & Defense handoff.

See the [Phase 3 handoff](docs/phase3_handoff.md) and [validation report](reports/phase3/Phase3_Report.md). The independent test partition remains reserved.


Done Phase 1 , 2 , 3 , 4 .

## 10. Repository

GitHub: https://github.com/Nadaa-Hamada/VisionGuard-AI
