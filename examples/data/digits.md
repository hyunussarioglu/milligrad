# Handwritten digits

Alpaydin, E. & Kaynak, C. (1998). [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49)
[Dataset]. UCI Machine Learning Repository.

The [dataset page](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits)
licenses these data under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).

The [example](../digits.py) uses two balanced subsets of the original
[UCI archive](https://archive.ics.uci.edu/static/public/80/optical+recognition+of+handwritten+digits.zip).
The archive's `optdigits.names` describes the split. The 30 writers in
the training set and 13 writers in the test set are distinct.

| File | Source | Rows per digit | Total |
| --- | --- | ---: | ---: |
| [digits_train.csv](digits_train.csv) | `optdigits.tra` | 40 | 400 |
| [digits_test.csv](digits_test.csv) | `optdigits.tes` | 20 | 200 |

To reproduce each subset, read the source lines in file order into a Python
list `rows`. Shuffle each file independently with `random.Random(42).shuffle(rows)`.
Scan in shuffled order, keeping the first 40 training or 20 test examples of
each label. Write the selected rows in that order with LF line endings.
The pixel values and labels are unchanged.

Each row contains 64 integers in row-major order followed by a label from 0
to 9. Each value counts the filled pixels in a 4×4 block of the original
32×32 bitmap. The example divides those counts by 16 to obtain an 8×8
grayscale image with intensities from 0 to 1.
