# Automatic Text Summarization with BART and T5

Project 5.2, Text Summarization. Two pre-trained Transformer models, `facebook/bart-base` and `google-t5/t5-small`, are fine-tuned on a CNN/DailyMail subset and compared with their original versions and with Lead-3, a simple baseline that takes the first three sentences of the article.

Author: Marinescu Andrei-Cristian

Notebook: [[Colab link]](https://colab.research.google.com/drive/15CFQU9ikAlC-hzjRZzt1W9dApm19Im_Y?usp=sharing)

## Results

Every system is compared with the reference summary written by journalists, stored in the `highlights` field of CNN/DailyMail. The references are the yardstick, so they have no row of their own in the table.

F1 × 100, on the same 1,000 test articles:

| System | ROUGE-1 | ROUGE-2 | ROUGE-L | ROUGE-Lsum |
|---|---|---|---|---|
| **T5-small fine-tuned** | **41.42** | **19.23** | **29.14** | **38.36** |
| BART-base fine-tuned | 41.15 | 18.61 | 27.86 | 37.96 |
| Lead-3 | 40.24 | 17.53 | 24.98 | 36.34 |
| BART-base original | 39.14 | 17.59 | 24.47 | 35.82 |
| T5-small original | 38.91 | 17.49 | 27.32 | 36.10 |

## Project structure

```text
DeepLearning/
├── [notebook_name].ipynb   the complete code
├── baseline/               the Lead-3 baseline
├── models/                 the fine-tuned models (on Drive only, too large for GitHub)
├── preds/                  the generated summaries, as CSV
└── figuri/                 the charts
```

The results are saved in:

| File | Content |
|---|---|
| `experimente_bart-base.csv`, `experimente_t5-small.csv` | settings and validation scores |
| `rezultate_test_1000.csv` | mean test scores |
| `statistici_rouge_test_1000.csv` | scores with 95% confidence intervals, ROUGE-L precision and recall |
| `scoruri_per_articol_test_1000.csv` | scores for each article and system |

## Requirements

- A Google account, for Colab and Drive
- GPU: the experiments were run on an NVIDIA Tesla T4
- Libraries:

```bash
pip install transformers datasets evaluate rouge_score accelerate sentencepiece pandas matplotlib
```

PyTorch is already installed in Colab. Versions used: [to be completed].

The dataset, [abisee/cnn_dailymail](https://huggingface.co/datasets/abisee/cnn_dailymail) version 3.0.0, is downloaded automatically.

## Full run

1. Open the notebook in Google Colab.
2. Enable the GPU: **Runtime → Change runtime type → T4 GPU**.
3. Create a folder named `DeepLearning` on Google Drive. If you put it elsewhere, change its path in the notebook.
4. Run the installation and import cells, then allow access to Drive.
5. Choose the `t5-small` model, with the settings from the table below, and run the training.
6. Repeat step 5 for `bart-base`.
7. Generate the summaries for the 1,000 test articles. They are saved in `preds/`.
8. Run the ROUGE evaluation, then the chart cells.

| Setting | BART-base | T5-small |
|---|---|---|
| Training articles | 25,000 | 25,000 |
| Validation articles | 1,000 | 500 |
| Test articles | 1,000 | 1,000 |
| Epochs | 2 | 2 |
| Learning rate | 3e-5 | 3e-4 |
| Effective batch size | 16 | 16 |
| Maximum input (tokens) | 512 | 512 |
| Prefix | none | `summarize: ` |
| fp16 | yes | no |
| Training time | 65.4 min | 97.3 min |

These times do not include summary generation and evaluation.

## Run without training

If the `preds/` folder already contains the summaries, the scores and charts can be redone without a GPU:

1. Run the import cells and the cell that connects to Drive.
2. **Do not use "Run all"**, because it could start the training again.
3. Run only the evaluation and chart cells.

## Troubleshooting

| Problem | Solution |
|---|---|
| `CUDA out of memory` | Restart the session. If it persists, reduce the batch size and increase gradient accumulation so that the effective batch size stays 16. |
| The files in `preds/` are not found | Check that Drive is connected and that the path to `DeepLearning` is correct. |
| The Colab session closes | In this project, a T4 session lasted at most about 4.5 hours. Train the models in separate sessions. |
| No GPU is available | Try again later. Recomputing the scores from `preds/` does not need a GPU. |

Scores may differ slightly between runs because of library versions and the GPU.
