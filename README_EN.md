
## Description

An interactive GUI application implementing the **K-Nearest Neighbors (KNN)** algorithm. The program loads training data from a file, displays it on a 2D plot, and allows classification of new points by clicking on the plot.

---

## Requirements

- Python 3.x
- `numpy`

Installation:

```
pip install numpy
```

---

## Running the program

```
python main.py
```

---

## Input file format

The program supports `.txt` and `.csv` files.

Each line should contain two features and a class label separated by commas:

```
x1,x2,category
5.1,3.5,1
4.9,3.0,2
6.3,3.3,3
```

- `x1`, `x2` - numeric feature values
- `category` - integer representing the class
- Header row is optional - the program detects it automatically
- Empty lines and invalid rows are ignored

Example data files are included in the project folder: `input.csv` and `input.txt`.

---

## How to use

1. Click **"Wczytaj dane"** and select a file with training data
2. Training points will appear on the plot as colored circles - each class has a different color
3. Set the classification parameters in the top panel
4. **Click anywhere on the plot** to classify a new point
5. The point will be drawn as a square in the color of the predicted class
6. The right panel will show classification details
7. The **"Wyczyść punkty"** button removes all clicked points from the plot

---

## Classification parameters

### Number of neighbors (k)

Range: 1-20. Determines how many nearest neighbors participate in voting. A small k gives more detailed class boundaries, a large k gives smoother ones.

### Distance metric

| Metric | Formula | Description |
|--------|---------|-------------|
| **Euclidean** | `sqrt((x1-x2)^2 + (y1-y2)^2)` | Straight-line distance |
| **Manhattan** | `|x1-x2| + |y1-y2|` | Sum of coordinate differences |

### Voting mode

| Mode | Description |
|------|-------------|
| **Simple** | Each neighbor gets one vote - the class with the most votes wins |
| **Weighted** | Closer neighbors have more influence - vote weight = `1 / distance^2` |

---

## Tie-breaking

When voting does not produce a clear winner:

1. The program checks which of the tied classes has more representatives in the training set - that class wins
2. If still undecided - the point is drawn as a **black square**

---

## Implementation details

- **Normalization** - data is scaled to the range [-1, 1] before classification, ensuring both features have equal influence regardless of their original scale
- **Distance tie handling** - if multiple points share the exact same distance as the k-th neighbor, all of them are included in the vote
- **Dynamic update** - changing any parameter (k, metric, voting mode) immediately reclassifies all previously clicked points
