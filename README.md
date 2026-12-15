# Toxic Language Detection

A bidirectional LSTM in PyTorch that classifies social media comments as toxic or non-toxic, with GloVe word embeddings.

This is the code behind a University of Calgary CPSC 571 research project by XinZhou Li, BoZheng Ma and Zonglin Zhang. The paper is included as [CPSC571__.pdf](CPSC571__.pdf).

## Dataset

The data comes from the Kaggle Jigsaw Toxic Comment Classification Challenge (Wikipedia comments labelled `toxic`, `severe_toxic`, `obscene`, `threat`, `insult` and `identity_hate`). This project keeps only the `toxic` flag and treats the task as binary classification.

| File | Contents |
|---|---|
| `train.csv` | Labelled training comments |
| `test.csv`, `test_labels.csv` | Test comments and labels; rows labelled `-1` (not scored) are dropped |
| `train_cleaned.csv`, `test_cleaned.csv` | Cleaned text and label, written by the notebook |

Cleaning lower-cases each comment and replaces every character that is not a letter or digit with a space.

## Approach and model

The notebook (`LSTM_model.ipynb`) builds a vocabulary of the 10,000 most frequent words and initialises the embedding layer with pre-trained 300-dimensional GloVe vectors (`glove.6B.300d`). The classifier is:

- embedding layer (300 dimensions, with dropout 0.5)
- 2-layer bidirectional LSTM, 256 hidden units per direction, dropout 0.5
- one linear output layer with a sigmoid decision, trained with binary cross-entropy

Training uses Adam (learning rate 1e-3), batch size 180 and 5 epochs. The trained weights are saved to `Model.pth`.

## Results

These figures are the outputs saved in `LSTM_model.ipynb`.

Training accuracy by epoch: 0.9494, 0.9633, 0.9667, 0.9686, 0.9704.

Evaluation output of the final run:

| Quantity | Value |
|---|---|
| Mean batch accuracy | 0.9744 |
| TP (toxic predicted toxic) | 12,133 |
| TN (non-toxic predicted non-toxic) | 143,351 |
| Toxic predicted non-toxic | 3,161 (printed as "FP") |
| Non-toxic predicted toxic | 926 (printed as "FN") |

Two things to know when reading these numbers:

- The four counts sum to 159,571, the size of the training file. The notebook builds its evaluation set from `train_cleaned.csv` rather than `test_cleaned.csv`, so this is not a held-out result.
- The notebook's `binary_acc` function assigns the labels FP and FN the other way round from the usual convention, which is why the table describes each count in words.

## Running it

The notebook was run with the following versions, and `torchtext.legacy` requires the older torchtext:

- Python 3.8
- PyTorch 1.8
- torchtext 0.9
- CUDA 11.1 (a GPU is used when available)
- NumPy, pandas and ipykernel (version is not important)

Place the Kaggle CSV files in the repository root and open `LSTM_model.ipynb`, then run all cells. The GloVe vectors are downloaded on first use into `.vector_cache/`, which is gitignored.

## Project structure

```
LSTM_model.ipynb   data cleaning, model, training and evaluation
Model.pth          saved model weights
CPSC571__.pdf      research paper
*.csv              Kaggle data and cleaned copies
```
