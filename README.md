# LSTM Text Generator

This project implements a character-level LSTM text generator using TensorFlow/Keras. It is trained on the Shakespeare dataset.

## Setup

1.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```

## Usage

Run the main script:
```bash
python lstm_text_generator.py
```

## How it working

1.  **Data Loading**: Downloads `shakespeare.txt`.
2.  **Preprocessing**: Lowercases text and removes punctuation.
3.  **Model**:
    - Embedding Layer
    - LSTM Layer (1024 units)
    - Dense Layer (Output vocab size)
4.  **Training**: Trains for 5 epochs (default) with Adam optimizer and Categorical Crossentropy loss.
5.  **Generation**: Seeding with "To be or not to be", it predicts the next character iteratively.

## Experimentation

To change hyperparameters, modify the `main()` function in `lstm_text_generator.py`:
- `seq_length`: Length of input sequences.
- `epochs`: Number of training epochs.
- `embedding_dim`: Size of embedding vector.
- `rnn_units`: Number of LSTM units.
