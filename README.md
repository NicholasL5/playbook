# Machine Learning Playbook

Learn machine learning from zero by building each algorithm yourself in NumPy.
The order follows Stanford's CS229 (Andrew Ng, Autumn 2018), with three
beginner modules added in front so you can start without a math or coding background.

This is an independent study guide. It is not affiliated with Stanford, and the
lessons and exercises are original.

## Start here

You need Python 3.10 or newer.

```
python -m venv .venv
.venv\Scripts\activate            # Windows
source .venv/bin/activate         # macOS / Linux
pip install -r requirements.txt
python check.py 00
```

The last command prints a list of `TODO`s. Your job is to turn them into `PASS`.

## How each module works

| File | What to do with it |
|---|---|
| `README.md` | Read the lesson. |
| `exercise.py` | Fill in every function that raises `NotImplementedError`. |
| `checks.py` | The tests. Run them with `python check.py 03`. |
| `solution.py` | Compare after you pass, or after 30 honest minutes stuck. |
| `demo.py` | See the finished algorithm run (modules 03 and 04). |

`python check.py 03 --solution` runs the same tests on the provided solution.

## Roadmap

The lecture column refers to the [Autumn 2018 syllabus](https://cs229.stanford.edu/syllabus-autumn2018.html).

| # | Module | You will build | CS229 lecture | Status |
|---|---|---|---|---|
| 00 | [Python and NumPy](modules/00-python-numpy/README.md) | Vectorised distance and scaling functions | Prerequisite | Ready |
| 01 | [Math you actually need](modules/01-math/README.md) | Projection, numerical gradient, Bayes' rule | Prerequisite | Ready |
| 02 | [Data workflow](modules/02-data-workflow/README.md) | Cleaning, splitting, scaling, baselines | Prerequisite | Ready |
| 03 | [Linear regression](modules/03-linear-regression/README.md) | Gradient descent, normal equation, locally weighted regression | 2–3 | Ready |
| 04 | [Logistic regression](modules/04-logistic-regression/README.md) | Sigmoid, log loss, Newton's method, precision and recall | 3 | Ready |
| 05 | Generative models | Gaussian discriminant analysis, naive Bayes | 5–6 | Planned |
| 06 | Support vector machines | Maximum margin, kernels | 6–7 | Planned |
| 07 | Bias, variance and regularisation | Ridge, cross-validation, model selection | 8 | Planned |
| 08 | Trees and ensembles | Decision tree, random forest, boosting | 9 | Planned |
| 09 | Neural networks | Backpropagation, a multi-layer network | 10–11 | Planned |
| 10 | Practical ML advice | Error analysis, debugging a model | 12 | Planned |
| 11 | Clustering | K-means, Gaussian mixtures, EM | 13 | Planned |
| 12 | Finding structure | Factor analysis, PCA, ICA | 14–15 | Planned |
| 13 | Planning | MDPs, value and policy iteration, LQR | 16–17 | Planned |
| 14 | Reinforcement learning | Q-learning, REINFORCE | 18–19 | Planned |
| 15 | Beyond CS229 | Attention, a small transformer, a capstone project | – | Planned |

## Study advice

- Go in order. Module 03 uses the gradient from 01 and the scaling from 02.
- Type the code yourself. Copying the solution feels like learning but isn't.
- Predict the output before you run anything. A wrong guess shows you what to reread.
- After each module, explain it aloud in five sentences without notes.

## Interactive figures

The [anatomy](https://github.com/wheresryan22/anatomy) skill (MIT) is installed in
`.claude/skills/anatomy`. It builds interactive figures that show an idea as a
physical machine. In Claude Code, try:

```
/anatomy explain gradient descent, interactive, save it in modules/03-linear-regression/figure
```

It needs Node.js 20.10+ and Chrome.
