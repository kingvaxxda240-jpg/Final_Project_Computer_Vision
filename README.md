# Khmer Handwritten Line OCR

Computer Vision course project, Cambodia Academy of Digital Technology (CADT).

The goal is to read one line of Khmer handwriting from an image and output it as Unicode text. This README covers my model, **PaddleOCR**. Each member of our team trained a different model, and the results are compared below.

## Model

**Author of this model:** Khorn Vannda

The notebook in this repository, `VANNDA_KHORN_Khmer_PaddleOCR_PPOCRv5.ipynb`, fine-tunes the PP-OCRv5 mobile recognizer.

| Setting | Value |
|---|---|
| Architecture | PPLCNetV3 backbone, SVTR neck, CTC head (plus an NRTR helper head during training) |
| Starting weights | PaddleOCR's Thai PP-OCRv5 mobile weights |
| Input | 48 px high, stretched 3x wider, padded to 1,600 px |
| Dictionary | 155 characters from the training set, plus space |
| Epochs / batch size / seed | 30 / 8 / 42 |
| Learning rate | 0.0003, with 2 warm-up epochs |
| Decoding | Greedy and CTC beam search (10), chosen on validation |
| Framework | PaddlePaddle 3.2.0, PaddleOCR v3.8.0 |

Khmer stacks subscripts and vowels, so many characters share a small width. Stretching the lines gives the CTC head more steps per character.

## Dataset

We use the course dataset, `khmer_hw_ocr_v1.0_gold`. It contains line images from CADT students' notebooks. Two students transcribed each page independently, and only lines where both transcriptions match exactly are kept.

| Split | Lines | Pages | Writers |
|---|---|---|---|
| Train | 1,606 | 363 | 36 |
| Val | 194 | 53 | 6 |
| Test | 217 | 51 | 6 |
| **Total** | **2,017** | **467** | **48** |

No writer appears in more than one split, so the test set measures performance on handwriting the model has never seen.

Each split folder holds the line images and a `metadata.csv` with these columns:

| Column | Meaning |
|---|---|
| `file_name` | Image file name |
| `text` | Correct transcription (Unicode NFC, zero-width spaces removed) |
| `script` | Script of the text, such as `khmer`, `latin` or `mixed` |
| `legibility` | How readable the line is, such as `clear` or `partly unclear` |
| `page_id` | Page the line came from |
| `writer_id` | Anonymous writer ID |

**The dataset is not included in this repository.** It is for this course only and must not be redistributed or uploaded publicly. Get it from the course. The ZIP file contains:

```
khmer_hw_ocr_v1.0_gold/
├── stats.json
├── train/   (images + metadata.csv)
├── val/     (images + metadata.csv)
└── test/    (images + metadata.csv)
```

To load the labels:

```python
import pandas as pd

train = pd.read_csv("khmer_hw_ocr_v1.0_gold/train/metadata.csv")
print(train[["file_name", "text"]].head())
```

## How to run

The notebook is made for Google Colab with a T4 GPU.

1. Open `VANNDA_KHORN_Khmer_PaddleOCR_PPOCRv5.ipynb` in Google Colab.
2. Choose **Runtime → Change runtime type → T4 GPU**.
3. Put `khmer_hw_ocr_v1.0_gold.zip` in your Google Drive, in `My Drive/Khmer_Handwriting_Recognition/data/`.
4. Choose **Runtime → Run all** and allow access to Google Drive. The notebook installs PaddlePaddle and PaddleOCR. If Colab asks you to restart, restart and run all again.
5. Wait for training to finish, at about 3 to 4 minutes per epoch. If Colab disconnects, run all again and training resumes from the last saved epoch.
6. When the settings are final, set `RUN_FINAL_TEST = True` in Phase 12 and run that cell once to score the test set.

Checkpoints and results are saved in `checkpoints/` and `outputs/` inside the same Drive folder.

## Evaluation

We report two metrics on the test set. Lower is better for both.

- **CER (character error rate):** the share of characters that are wrong
- **WER (word error rate):** the share of words that are wrong

```
error rate = (substitutions + deletions + insertions) / length of the correct text
```

Length is counted in characters for CER and in words for WER. Extra predicted text counts as insertions, so the error rate can go above 100%.

The notebook splits words at spaces. Khmer does not normally put spaces between words, so one wrong character can make a long stretch of text count as wrong. This makes WER much higher than CER.

## Results

| Model | Test CER (%) | Test WER (%) |
|---|---|---|
| Khmer-TrOCR-OCR | **19.2** | **80.35** |
| CRNN + CTC (Beam 10) | 21.7 | 85.74 |
| KhmerHW-CRNN | 27.58 | 92.49 |
| PARSeq-tiny (EXP-03) | 63.5 | 105.97 |
| **PaddleOCR (PP-OCRv3), my model** | 77.42 | 112.717 |

These scores come from our team's results slide, which labels my model PP-OCRv3. The notebook in this repository uses PP-OCRv5, and its saved output does not include a test score.

Khmer-TrOCR-OCR had the lowest error rates. My PaddleOCR model had the highest, with a test CER of 77.42%, so it is not yet accurate enough for practical use.

## Limitations

- The training set is small (1,606 lines from 36 writers).
- The test set has only 6 writers, so scores may change with other handwriting.

## Author

Khorn Vannda

## Lecturers

- Soklong HIM
- Dr. Rottana Ly
