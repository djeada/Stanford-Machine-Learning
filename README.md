# Stanford Machine Learning

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Notes and solved exercises that follow Andrew Ng's [Machine Learning course](https://www.coursera.org/learn/machine-learning). Every formula is derived, and then worked through by hand on an example small enough to check with a pencil. The figures and the numbers come from real calculations that you can run.

![Training and test cost of the digit network, and gradient descent from random and from equal weights](slides/resources/plots/09_digits.svg)

*A network learns to read handwritten digits. On the left, without a penalty its cost on new images falls and then climbs again. On the right, if all weights start equal, it hardly learns at all. From [Neural Networks: Learning](slides/09_neural_networks_learning.md).*

You need school calculus and a little Python. The linear algebra is explained in [note 3](slides/03_review_of_linear_algebra.md).

## The Notes

The numbers follow the course. Its week 5 was an introduction to Octave, so there is no note 5; the examples here use Python.

| | Note | A question it answers |
| --: | --- | --- |
| 1 | [Introduction](slides/01_introduction_to_machine_learning.md) | What does it mean that a program learns? |
| 2 | [Linear Regression](slides/02_linear_regression.md) | How do we find the best line through the data? |
| 3 | [Linear Algebra](slides/03_review_of_linear_algebra.md) | Why do matrices make everything shorter? |
| 4 | [Several Variables](slides/04_linear_regression_multiple_variables.md) | Can an extra bedroom make a house cheaper? |
| 6 | [Logistic Regression](slides/06_logistic_regression.md) | How do we predict yes or no, and how sure are we? |
| 7 | [Regularization](slides/07_regularization.md) | How do we keep a model from learning the noise? |
| 8 | [Neural Networks: Representation](slides/08_neural_networks_representation.md) | What can a network express that a line cannot? |
| 9 | [Neural Networks: Learning](slides/09_neural_networks_learning.md) | How do we get 10 285 slopes for the price of a few predictions? |
| 10 | [Advice for Applying Machine Learning](slides/10_applying_machine_learning_advice.md) | The model is bad. Do we need more data or a better model? |
| 11 | [Machine Learning System Design](slides/11_machine_learning_system_design.md) | Why is 99% accuracy sometimes worthless? |
| 12 | [Support Vector Machines](slides/12_support_vector_machines.md) | Which of all separating lines is the best? |
| 13 | [Clustering](slides/13_clustering.md) | How do we find groups when nobody has named them? |
| 14 | [Dimensionality Reduction](slides/14_dimensionality_reduction.md) | How much of the data can we throw away? |
| 15 | [Anomaly Detection](slides/15_anomaly_detection.md) | How do we recognise a failure we have never seen? |
| 16 | [Recommendation Systems](slides/16_recommendation_systems.md) | How do we guess what you think of a film you have not rated? |
| 17 | [Large-Scale Machine Learning](slides/17_large_scale_machine_learning.md) | What do we do when one step takes an hour? |
| 18 | [Photo OCR](slides/18_photo_ocr.md) | Which part of a long pipeline deserves the work? |

Each note ends with questions and answers.

## The Exercises

Solutions to the eight programming exercises, as notebooks that explain each step. The algorithms are written with NumPy, and compared with a library or a closed formula where there is one.

| | Notebook | Data |
| --: | --- | --- |
| 1 | [Linear regression](src/exercise_1/src/main.ipynb) | food trucks and house prices |
| 2 | [Logistic regression](src/exercise_2/src/main.ipynb) | exam scores and microchips |
| 3 | [One against all, and a trained network](src/exercise_3/src/main.ipynb) | 5000 handwritten digits |
| 4 | [Training a neural network](src/exercise_4/src/main.ipynb) | the same digits |
| 5 | [Bias and variance](src/exercise_5/src/main.ipynb) | water flowing out of a dam |
| 6 | [Support vector machines](src/exercise_6/src/main.ipynb) | three toy problems and spam |
| 7 | [K-means and principal components](src/exercise_7/src/main.ipynb) | a photo and 5000 faces |
| 8 | [Anomalies and recommendations](src/exercise_8/src/main.ipynb) | servers and film ratings |

If you are taking the course, try an exercise yourself before you read its solution.

## Running the Code

```bash
git clone https://github.com/djeada/Stanford-Machine-Learning.git
cd Stanford-Machine-Learning
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python examples/verify_notes.py          # run the example of every note
python -m unittest discover -s tests     # recompute the numbers quoted in the text
jupyter notebook src/exercise_1/src/main.ipynb
```

Each figure is drawn by the script of the same number in [`slides/resources/`](slides/resources/).

## See Also

- [The course on Coursera](https://www.coursera.org/learn/machine-learning). It has been replaced by a newer specialization in Python; these notes follow the original.
- [Alex Holehouse's notes](http://www.holehouse.org/mlclass/) on the same lectures.

This is a private collection of notes and not official course material. Corrections are welcome, as an [issue](https://github.com/djeada/Stanford-Machine-Learning/issues) or a pull request.

## License

[MIT](LICENSE). The exercise sheets and data sets belong to the course.
