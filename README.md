# Ranks of Monomials and Elementary Symmetric Polynomials
<p align="center"><a href="[https://arxiv.org/abs/2612.34894](https://arxiv.org/abs/2612.34894)"><img src="https://img.shields.io/badge/arXiv-2612.34894-red?logo=arxiv&logoColor=white" alt="arXiv"></a></p>

This repository contains MATLAB code for the numerical experiments in the paper
"Ranks of Monomials and Elementary Symmetric Polynomials".

## A 12-term Waring decomposition of $\sigma_{4,5}$

[search_sigma_4_5.py](search_sigma_4_5.py) searches for a 12-term Waring decomposition of the degree-four elementary symmetric polynomial in five variables,

$$
\sigma_{4,5}(x_1,\ldots,x_5)=\sum_{i=1}^{5}\prod_{\substack{1\le j\le 5 \\ j\ne i}}x_j.
$$

## Run

In a fresh Python 3.12 or 3.13 environment, install NumPy and the CPU build of PyTorch. Run the commands from this folder.

```sh
python -m pip install numpy==2.1.2
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python search_sigma_4_5.py
```

To rerun the zero-based restart 50 and save its result, use the following command.

```sh
python search_sigma_4_5.py --trial-index 50 --output result.json
```

The script prints the relative coefficient residual for each restart. For each verified decomposition it prints the rational weight and the integer coefficient vector of each linear form. In the JSON report, a term with `coefficient` $q$ and `linear_form` $(a_1,\ldots,a_5)$ represents $q(a_1x_1+\cdots+a_5x_5)^4$. The report also records settings, environment versions, restart seeds, and exact certificates. The process exits with status `0` if at least one exact decomposition is verified and status `1` if the search completes without one.

## Method and settings

Write the candidate as $\sum_{s=1}^{12}\lambda_s L_s(x)^4$, where $L_s$ are real linear forms with unit-normalized coefficient vectors and $\lambda_s$ are real weights.

<p align="center">
  <img src="./Fig1.png" width="650"
       alt="Depth-three powering circuit that computes linear forms, raises them to the fourth power, and sums them with weights.">
</p>

Let $A$ contain the coefficients of the 12 fourth powers as its columns, and let $c$ contain the target coefficients. The optimization minimizes

$$
\mathcal{L}=\frac{\lVert A\lambda-c\rVert_2^2}{\lVert c\rVert_2^2}.
$$

Each restart begins from Gaussian random parameters. Adam updates both the linear-form parameters and the weights. After each Adam update, linear least squares recomputes the weights for the current forms. L-BFGS jointly refines both parameter blocks from the best Adam checkpoint. The search also tries a final least-squares weight fit and reports the residual of the best retained parameters.

The default settings use CPU `float64`, four PyTorch threads, 20 restarts, 2,500 Adam steps with learning rate `0.025`, and up to 200 L-BFGS iterations per restart. The seed of restart $i$ is $20260702+10000\cdot12+i$. A restart is counted as numerically near-exact when $\sqrt{\mathcal L}<10^{-6}$.

For each candidate, the script rounds the direction ratios to recover integer linear forms and approximates the weights by rationals of denominator at most six before adjusting for the rescaling. It verifies the resulting identity by expanding the fourth powers and comparing all 70 coefficients in exact rational arithmetic. The exact identity certifies the Waring rank upper bound.

## Reference run

On Windows with Python 3.13.5, NumPy 2.1.2, and PyTorch 2.9.1+cpu, two of the 20 default restarts recovered an exact 12-term decomposition.

| Restart index | Seed | Relative coefficient residual before rounding |
| ---: | ---: | ---: |
| 15 | 20380717 | `3.365900e-11` |
| 17 | 20380719 | `1.295379e-11` |

Both decompositions agree with the formula below up to a permutation of the variables, a reordering of the terms, and signs of the linear forms. Floating-point residuals and the successful restart indices can vary across environments.

## Recovered decomposition

The 12-term identity is

```math
\begin{aligned}
\sigma_{4,5}={}&\frac{1}{128}(x_1+x_2+x_3+x_4+2x_5)^4 \\
&-\frac{1}{384}(x_1+x_2+x_3+x_4-2x_5)^4 \\
&-\frac{1}{192}(x_1+x_2+x_3-x_4+2x_5)^4 \\
&-\frac{1}{192}(x_1+x_2-x_3+x_4+2x_5)^4 \\
&-\frac{1}{192}(x_1-x_2+x_3+x_4+2x_5)^4 \\
&-\frac{1}{192}(-x_1+x_2+x_3+x_4+2x_5)^4 \\
&+\frac{1}{384}(x_1+x_2-x_3-x_4+2x_5)^4 \\
&+\frac{1}{384}(x_1-x_2+x_3-x_4+2x_5)^4 \\
&+\frac{1}{384}(-x_1+x_2+x_3-x_4+2x_5)^4 \\
&+\frac{1}{384}(x_1-x_2-x_3+x_4+2x_5)^4 \\
&+\frac{1}{384}(-x_1+x_2-x_3+x_4+2x_5)^4 \\
&+\frac{1}{384}(-x_1-x_2+x_3+x_4+2x_5)^4.
\end{aligned}
```
