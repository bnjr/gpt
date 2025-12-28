# GPT Evolution

This project demonstrates the step-by-step evolution of a GPT (Generative Pre-trained Transformer) model, from a simple Bigram baseline to a full Transformer architecture. It includes a FastAPI backend to serve the models and a React/Vite frontend for interactive text generation and comparison.

## Architecture Evolution

The project follows a modular approach, building complexity layer by layer:

1.  **Bigram Baseline**: A simple model that predicts the next character based only on the current character.
2.  **Single-Head Attention (v1)**: Introduces the self-attention mechanism, allowing the model to look at previous characters in the sequence.
3.  **Multi-Head Attention (v2)**: Uses multiple attention heads in parallel to capture different types of relationships in the text.
4.  **Feed-Forward Network (v3)**: Adds a position-wise feed-forward network with residual connections.
5.  **Transformer Block (v4)**: Combines Multi-Head Attention and Feed-Forward layers into a single block with Layer Normalization.
6.  **Full GPT**: The final iteration, scaling up the number of blocks and embedding dimensions.

## Project Structure

- `src/`: Main source code directory.
  - `api/`: FastAPI server implementation (`server.py`).
  - `models/`: Model architecture definitions (`architectures.py`).
  - `scripts/`: Utility scripts for training (`train.py`) and comparison (`compare.py`).
- `frontend/`: React/Vite application for the user interface.
- `models/`: Trained model weights (`.pth` files).
- `data/`: Dataset used for training (`input.txt`).
- `iterations/`: Checkpoints or intermediate outputs from different stages (if applicable).

## Prerequisites

- Python 3.9+
- Node.js 18+
- npm (Node Package Manager)

## Getting Started

### 1. Backend Setup

1.  Navigate to the root directory.
2.  Create and activate a virtual environment:
    ```bash
    python -m venv .venv
    source .venv/bin/activate  # On Windows: .venv\Scripts\activate
    ```
3.  Install dependencies:
    ```bash
    pip install torch fastapi uvicorn
    ```
4.  Run the API server:
    ```bash
    python -m src.api.server
    ```
    The API will be available at `http://localhost:8000`. You can view the interactive documentation at `http://localhost:8000/docs`.

### 2. Frontend Setup

1.  Navigate to the `frontend/` directory:
    ```bash
    cd frontend
    ```
2.  Install dependencies:
    ```bash
    npm install
    ```
3.  Run the development server:
    ```bash
    npm run dev
    ```
    The application will be available at `http://localhost:5173`.

## Usage

- **Text Generation**: Select a model from the dropdown (or multiselect) and provide an optional prompt to generate text.
- **Comparison**: Use the UI to compare the output quality across different stages of the model's evolution.
- **Training**: You can retrain models using the `src/scripts/train.py` script.

## Core Principles

- **KISS**: Keep It Simple, Stupid. Architectural decisions are explained simply.
- **Modularity**: Each evolution step is isolated for clarity.
- **Scalability**: The final GPT architecture is designed to be easily scaled with more layers and parameters.
