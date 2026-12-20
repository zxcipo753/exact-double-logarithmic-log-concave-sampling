# The Exact Double-Logarithmic Query Exponent for Well-Conditioned Log-Concave Sampling

[Qian Peng](https://orcid.org/0009-0009-2486-2485) (corresponding author, [email](mailto:qianpeng@student.unimelb.edu.au)) and [Peiwei Wu](https://orcid.org/0009-0008-3096-1669)  
December 20, 2026

[Read the paper](main.pdf) · [LaTeX source](main.tex) · [Verification program](verify.py) · [Citation metadata](CITATION.cff)

## Results

Given the mode of a density proportional to $\exp(-V)$ on $\mathbb R^d$, one query returns the exact value and gradient of $V$ at an arbitrary point. The potential has lower curvature one and $\kappa$-Lipschitz gradient. Let $N$ be the minimum uniform cap on the number of queries on every execution for error $1/4$ in the unconditional output law. Computation between queries is unrestricted.

For every fixed $\kappa>1$, including $\kappa=2$, and all sufficiently large $d$, write $L=\log d$. Theorem 1 gives

$$
c\sqrt{L/\log L}\le \log N\le C_\kappa\sqrt{L\log L},
\qquad
\lim_{d\to\infty}\frac{\log\log N}{\log\log d}=\frac12.
$$

The order of $\log N$ at fixed conditioning remains open up to a factor of order $\log L$. The bounds apply separately to total variation, either orientation of relative entropy and unnormalized Euclidean $W_2$.

* **Theorem 2.** For $D=\log(1/(\kappa-1))$ and fixed $0<\gamma,\eta<1/2$, the range $L^{1/2+\gamma}\le D\le(1/2-\eta)L$ has $\log(1+N)=\Theta_{\gamma,\eta}((L/D)\log L)$. If $(\kappa-1)\sqrt d\le1/4$, the mode plus a standard Gaussian suffices.
* **Theorem 3.** For $D=\log(1/\min(1,\kappa-1))$, integers $H,J\ge1$ with $HD+10^5H^2J\log\lceil L\rceil\le L/2$ force at least $(J+1)^H-1$ queries. This remains true on smooth instances with the mean supplied and one draw from an unknown smooth positive even law with density ratio in $[1/100,3]$ relative to the target. For a worst-case expected budget divide the lower bound by $100$.
* **Theorem 4.** One procedure using only gradients attains all four errors simultaneously. For $0<\varepsilon\le1/4$ and $m=\max(m_0,\lceil\log(d\kappa/\varepsilon)\rceil)$ it uses at most $C\kappa m^2\exp(C\sqrt{m\log m})$ calls. A point within known distance $D_0$ of the mode costs an additional $O_\kappa(1+\log(1+D_0))$ calls for this general bound.

Sections 2–4 prove the lower bound. Sections 5–8 derive the conditional flow, its high-order estimates and the two finite formulas. Sections 9–11 replace every mean with gradient queries and control both cost and error. Section 12 handles posterior decoding, the proximal chain, the entropy bounds and the direct near-Gaussian algorithm. The paper derives the estimates it needs. [Earlier work by Wu and Peng](https://doi.org/10.5281/zenodo.25423183) is cited for historical context.

## Reproduction

Run these commands from the directory containing the source and program.

~~~sh
python3 -I -B verify.py
tectonic main.tex
~~~

The program uses only the Python 3.8+ standard library. The paper is a single LaTeX source with an inline bibliography. Tectonic may download TeX resources at first use. To retain the final TeX log for inspection, run `tectonic --keep-logs main.tex`.

The 19 diagnostic groups include exact rational checks and two numerical tests of the recursive accounting. The seeded scalar circuit uses substitute affine rows and a hyperbolic-tangent gradient. The label test follows one adverse sequence of transitions. The symbolic mixture test compares series through degree six for the row adjoint and degree five for the mixed second derivative. Negative controls exercise a transposed kernel, a missing subset term, an uncorrected singular cell, shared center noise and an omitted inner translation. Separate tests cover tensor contractions, angular separation, warm-start constants and calculations for restricted quadrature and window constructions.

These checks do not implement the full sampler, benchmark its runtime, or formally certify the asymptotic theorems.
