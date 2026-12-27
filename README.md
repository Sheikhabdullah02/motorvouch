# Motorvouch: car evaluation with a decision model

Predicts whether a buyer would accept a car from six ratings: price, running costs, doors, seats, boot and safety.

![How much accuracy drops when each rating is scrambled](importance.png)

## What it found

| | Accuracy on 432 unseen cars |
|---|---|
| Always answer "no" | 70.1% |
| Logistic regression | 84.5% |
| Decision tree | **98.4%** |

Safety and the number of seats matter most: a car that fails either is never accepted.

An earlier version scored 74.4%, barely better than always saying no. It had turned words into numbers alphabetically, so "high, low, medium" became 1, 2, 3. Putting each rating in its real order fixed it.

## Run it

```bash
pip install -r requirements.txt
```

```bash
python motorvouch.py
```

## Test it

```bash
python -m unittest
```

## Limits

The data is the public [UCI Car Evaluation set](https://archive.ics.uci.edu/dataset/19/car+evaluation). It lists every combination of the six ratings, judged by a fixed set of rules, so the tree is mostly recovering those rules. Real buyers would be harder to predict.
