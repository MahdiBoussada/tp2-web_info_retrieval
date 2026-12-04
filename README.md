# IR TP2: Term Weighting (TF, DF, IDF, and TF-IDF)

## Repository Structure
```text
tp2-web_info_retrieval/
├── README.md
├── TP2_WEB_INFORMATION_RETREIVAL_Brahim_Mehdi_Boussada.ipynb
├── requirements.txt
└── results_TP2/
    ├── tf_matrix.csv
    ├── normalized_tf_matrix.csv
    ├── df_idf_comparison.csv
    ├── tfidf_raw_matrix.csv
    └── tfidf_normalized_matrix.csv
```

## How to Run
1. Install external dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Open `TP2_WEB_INFORMATION_RETREIVAL_Brahim_Mehdi_Boussada.ipynb` in Google Colab or Jupyter Notebook and run all cells sequentially.
3. All CSV matrices and tables are exported automatically into `results_TP2/`.

## Functions Implemented from Scratch
- `compute_tf(document)`: Counts raw term occurrences using `collections.Counter`.
- `compute_normalized_tf(document)`: Divides each term's raw count by the total number of tokens in the document.
- `build_tf_matrices(documents, vocabulary)`: Constructs raw TF and normalized TF matrices strictly following the fixed vocabulary order `[information, retrieval, system, model]`.
- `compute_df(documents, vocabulary)`: Computes document frequency by counting each term at most once per document.
- `compute_idf(df, n_documents)`: Computes IDF-1 using `math.log10(N / df(t))`.
- `compute_idf_smooth(df, n_documents)`: Computes IDF-2 using `math.log10(1 + N / df(t))`.
- `compute_tfidf_matrix(tf_matrix, idf_values, vocabulary)`: Computes `w(t, d) = tf(t, d) * idf(t)` for both raw and normalized TF matrices.

## Library Functions Used for Verification
- `sklearn.feature_extraction.text.TfidfVectorizer(vocabulary=VOCABULARY, lowercase=False, sublinear_tf=False, smooth_idf=False, norm=None)`
- `sklearn.feature_extraction.text.CountVectorizer(vocabulary=VOCABULARY, lowercase=False)`
- `pandas.DataFrame` (used strictly for table display and CSV export).

## Main Results

### DF and IDF Comparison
| Term | DF | IDF-1 (log10(N/df)) | IDF-2 (log10(1 + N/df)) |
| --- | --- | --- | --- |
| information | 3 | 0.124939 | 0.367977 |
| retrieval | 3 | 0.124939 | 0.367977 |
| system | 3 | 0.124939 | 0.367977 |
| model | 2 | 0.30103 | 0.477121 |

### TF-IDF Matrix (Raw TF × IDF-1)
| Document | information | retrieval | system | model |
| --- | --- | --- | --- | --- |
| D1 | 0.124939 | 0.249877 | 0.124939 | 0.0 |
| D2 | 0.124939 | 0.0 | 0.374816 | 0.0 |
| D3 | 0.0 | 0.124939 | 0.124939 | 0.30103 |
| D4 | 0.124939 | 0.124939 | 0.0 | 0.60206 |

### TF-IDF Matrix (Normalized TF × IDF-1)
| Document | information | retrieval | system | model |
| --- | --- | --- | --- | --- |
| D1 | 0.031235 | 0.062469 | 0.031235 | 0.0 |
| D2 | 0.031235 | 0.0 | 0.093704 | 0.0 |
| D3 | 0.0 | 0.041646 | 0.041646 | 0.100343 |
| D4 | 0.031235 | 0.031235 | 0.0 | 0.150515 |

## Main Conclusions & scikit-learn Comparison
- **Discriminative weighting:** `model` appears in only 2 of 4 documents (`DF = 2`), giving it the highest IDF under both conventions (`IDF-1 = 0.301030`, `IDF-2 = 0.477121`). This resolves the 3-way raw TF tie in `D3` (`retrieval`, `system`, `model` all equal to `1`) in favor of `model`.
- **Document-length normalization:** Normalizing TF preserves the top-weighted term inside each individual document (`D1: retrieval`, `D2: system`, `D3: model`, `D4: model`), but changes cross-document comparisons: in `Normalized TF-IDF`, `model` in the shorter `D3` (`0.100343`) outweighs `system` in the longer `D2` (`0.093704`), reversing their order from `Raw TF-IDF` (`0.301030` vs. `0.374816`).
- **IDF-1 vs. IDF-2:** When a term occurs in all documents (`DF = N`), `IDF-1` yields `0` and removes the term's contribution, whereas `IDF-2` yields `log10(2) ≈ 0.301030`, maintaining a positive lower bound.
- **Verification with `scikit-learn`:** Raw TF counts match 100%. `TfidfVectorizer` produces larger TF-IDF values even with `smooth_idf=False` and `norm=None` because it computes `ln(N / df(t)) + 1` (natural log plus an additive `1`) instead of `log10(N / df(t))`. Transforming `scikit-learn`'s IDF via `(idf_sk - 1) / ln(10)` reproduces our from-scratch IDF-1 and TF-IDF matrices exactly.
