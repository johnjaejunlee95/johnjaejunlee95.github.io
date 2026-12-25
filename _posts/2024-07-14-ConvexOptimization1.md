---
layout: distill
title: "[Theoretical Background] Convex Optimization 1"
date: 2024-07-14 00:00:00 +0000
description: >
  This year, I took my first graduate course on optimization. In deep learning, optimization theory gives us the mathematical tools to check whether training actually converges and how fast it gets there. Although my earlier posts focused on meta-learning and generative models (and I promised to cover foundation models next), I also wanted to share some of the mathematical foundations from my coursework. Now that my notes are organized, I plan to post them regularly with no more excuses.
authors:
  - name: Jae-Jun Lee
    affiliations:
      name: UNIST
bibliography: blogs.bib
comments: true
hidden: false
tags: [Convex, Optimization, Gradient Descent]
mathjax: true
_meta: >
  <meta name="twitter:card" content="summary">
  <meta name="twitter:title" content="[Theoretical Background] Convex Optimization 1">
  <meta name="twitter:description" content="This year, I took my first graduate course on optimization. In deep learning, optimization theory gives us the mathematical tools to check whether training actually converges and how fast it gets there. Although my earlier posts focused on meta-learning and generative models (and I promised to cover foundation models next), I also wanted to share some of the mathematical foundations from my coursework. Now that my notes are organized, I plan to post them regularly with no more excuses.">
---

$\star$ Before getting started, I am skipping basic definitions of convex and non-convex functions along with standard deep learning formulas. Plenty of blog posts already explain those well, so there is little reason to repeat them here. Instead, this series focuses on the *why* and the *how*, especially the step-by-step derivations.

## Why Convex Optimization?

Most problems we care about in practice are non-convex. Analyzing non-convex objectives directly requires tighter approximations and more delicate proofs, which quickly becomes costly and messy. Assuming that a function $f$ is <mark style="background: orange">convex</mark> over a reasonable domain makes analysis far more tractable: every local minimum of a <mark style="background: orange">convex</mark> function is automatically a global minimum, so finding a local optimum solves the entire problem.

*In optimization, algorithms are commonly grouped by the order of derivative information they use:*

**$\star$ Taxonomy:**

- <mark style="background-color:rgba(255,25,0,0.4); color:black!important">Zeroth Order</mark>: Function values only
- <mark style="background-color:rgba(255,25,0,0.4); color:black!important">$1^{st}$ Order</mark>: First derivatives (GD, SGD, mini-batch GD, etc.)
- <mark style="background-color:rgba(255,25,0,0.4); color:black!important">$2^{nd}$ Order</mark>: Second derivatives / Hessians (Newton methods, etc.)

<br>

## Example: Gradient Descent 

Gradient Descent (GD) is one of the most basic methods for minimizing an objective in deep learning. Most practitioners reach for variants like SGD or Adam in day-to-day training, yet understanding why plain GD converges makes those modern optimizers much easier to grasp.

Below, we walk through how GD optimizes a convex objective and how its convergence rate behaves under our first set of assumptions.

## Problem Formulation 1 <br>(Assumption: $L$-Lipschitz)

Start with the unconstrained optimization problem:

$$\min\limits_{x \in \mathbb{R}^d} f(x)$$ 

where $f$ is a differentiable convex function.

GD minimizes this objective iteratively via:

$$x_{k+1} = x_k -\gamma \nabla f(x_k)$$

​where $\gamma > 0 $ is the step size (learning rate).

Assuming the iterates do not diverge, we judge an optimization algorithm by how quickly it approaches the optimum $x^\star$. The standard way to quantify that speed is an upper bound on the suboptimality after $T$ iterations:

<mark style="background:skyblue" >Theorem 1:</mark> Let $f$ be convex and $L$-Lipschitz continuous. Then gradient descent with $\gamma = \frac{\mid\mid x_1 - x^\star\mid\mid}{L\sqrt{T}}$  satisfies:

$$f \left ( \frac{1}{T} \sum_{k=1}^T x_k  \right) - f(x^{\star}) \leq \frac{|| x_1 - x^\star || L}{\sqrt{T}} \Rightarrow \mathcal{O}(\frac{1}{\sqrt{T}})$$


### Proof:

We can set up the proof using standard geometric properties of convex projections. When projecting a point $z$ onto a convex set to get $\pi_c(z)$, the angle with any point $x$ in the set is obtuse (giving a non-positive inner product), and the Pythagorean relation yields $\mid\mid \pi_c (z)  - x\mid\mid \leq \mid\mid z - x \mid\mid$. In the derivation below, we will also use the inner-product identity $\mathbf{\left<a,b\right> = \frac{1}{2}(\mid\mid a\mid\mid^2 + \mid\mid b\mid\mid ^2 -\mid\mid a-b\mid\mid ^2)}$.

Starting from first-order convexity, we expand the suboptimality at step $k$:



$$
\begin{align}
f(x_k) - f(x^\star) &\leq \; \;\left<\nabla f(x_k) \;, \; x_k - x^\star \right> \; \rightarrow \text{1st order convexity}\\
&= \; \left<-\frac{1}{\gamma}(x_k - x_{k+1}) \;,\; x_k - x^\star\right> \; \rightarrow \text{$x_{k+1} - x_k = - \gamma \nabla f(x_k)$ }\\
&= \frac{1}{2\gamma} \left[ \; \mid\mid x_k - x_{k+1}\mid\mid ^2 + \mid\mid x_k - x^\star\mid\mid ^2 - \mid\mid (x_k - x_{k+1}) - (x_k - x^\star)\mid\mid ^2 \; \right] \rightarrow  \; \text{pythagoras theorem}\\
&=\frac{1}{2\gamma} \left[ \; \mid\mid x_k - x^\star\mid\mid ^2 +\mid\mid \gamma \nabla f(x_k)\mid\mid ^2 - \mid\mid  x_{k+1}-  x^\star\mid\mid ^2 \; \right] \\
&= \frac{1}{2\gamma} \left[ \; \mid\mid x_k - x^\star\mid\mid ^2 - \mid\mid x_{k+1} - x^\star\mid\mid ^2 \right] + \frac{\gamma}{2} \mid\mid \nabla f(x_k)\mid\mid ^2
\end{align}
$$



Because $f$ is differentiable and $L$-Lipschitz continuous, its gradient norm is bounded by $\mid \nabla f (x) \mid \leq L$. Substituting $\frac{\gamma}{2} \mid\mid \nabla f(x_k)\mid\mid ^2 \leq \frac{\gamma L^2}{2}$ gives:

$$
\begin{align}
\frac{1}{2\gamma} \bigg [ \; \mid\mid x_k - x^\star\mid\mid ^2 - \mid\mid x_{k+1} - x^\star\mid\mid ^2 \bigg] + \frac{\gamma}{2} \mid\mid \nabla f(x_k)\mid\mid ^2 \\ \leq  \frac{1}{2\gamma} \bigg [ \; \mid\mid x_k - x^\star\mid\mid ^2 - \mid\mid x_{k+1} - x^\star\mid\mid ^2 \bigg] + \frac{\gamma}{2} L^2
\end{align}
$$


Writing this inequality out for each iteration $k = 1, 2, \dots, T$:


$$
\begin{align}
f(x_1) - f(x^\star) &\leq \frac{1}{2\gamma} \bigg [ \; \mid\mid x_1 - x^\star\mid\mid ^2 - \mid\mid x_{2} - x^\star\mid\mid ^2 \bigg] + \frac{\gamma L^2}{2} \\
f(x_2) - f(x^\star) &\leq \frac{1}{2\gamma} \bigg [ \; \mid\mid x_2 - x^\star\mid\mid ^2 - \mid\mid x_{3} - x^\star\mid\mid ^2 \bigg] + \frac{\gamma L^2}{2} \\
&\;\;\vdots \\
f(x_k) - f(x^\star) &\leq \frac{1}{2\gamma} \bigg [ \; \mid\mid x_k - x^\star\mid\mid ^2 - \mid\mid x_{k+1} - x^\star\mid\mid ^2 \bigg] + \frac{\gamma L^2}{2} \\
&\;\;\vdots \\

\end{align}
$$


Averaging both sides across all $T$ steps telescopes the distance terms:


$$
\frac{1}{T} \sum_{k=1}^T \bigg[ f(x_k) - f(x^\star)\bigg] \leq \frac{1}{T*2\gamma} \bigg[ ||x_1 - x^\star||^2 - ||x_{T+1} - x^\star||^2 \bigg] + \frac{\gamma L^2}{2}
$$


Since $-||x_{T+1} - x^\star||^2$ is always non-positive, dropping it preserves the upper bound:

$$\Rightarrow \frac{1}{T*2\gamma} \left[ || x_1 - x^\star || ^2 - || x_{T+1} - x^\star || ^2 \right] \leq \frac{1}{T*2\gamma} \cdot || x_1 - x^\star || ^2$$

Next, by Jensen's Inequality$^*$ (which holds because $f$ is <mark style="background: orange">convex</mark>), we have $f(\frac{1}{T} \sum_{k=1}^Tx_k) \leq \frac{1}{T} \sum_{k=1}^Tf(x_k)$.

$^*$Jensen's Inequality: If $f$ is <mark style="background: orange">convex</mark>, then $f(\mathbb{E}[x])\leq \mathbb{E}[f(x)]$.

Combining these two bounds yields:


$$
\begin{align}
f(\frac{1}{T} \sum_{k=1}^Tx_k) - f(x^\star) &\leq \frac{1}{T} \sum_{k=1}^Tf(x_k) - f(x^\star) \leq \frac{\mid\mid x_1 - x^\star\mid\mid ^2}{2\gamma T} + \frac{\gamma L^2}{2} \\
\Rightarrow f(\frac{1}{T} \sum_{k=1}^Tx_k) - f(x^\star) &\leq \frac{\mid\mid x_1 - x^\star\mid\mid ^2}{2\gamma T} + \frac{\gamma L^2}{2} \\
\end{align}
$$


Finally, plugging in the step size $\gamma = \frac{\mid\mid x_1 - x^\star\mid\mid}{L\sqrt{T}}$ gives:


$$
\begin{align}
f(\frac{1}{T} \sum_{k=1}^Tx_k) - f(x^\star) &\leq \frac{|| x_1 - x^\star|| ^2}{2\gamma T} + \frac{\gamma L^2}{2} \\
&= \frac{L \sqrt{T}}{|| x_1 - x^\star|| } * \frac{|| x_1 - x^\star|| ^2}{2 T} + \frac{L^2|| x_1 - x^\star || }{2*L \sqrt{T}} \\
&= \frac{L\sqrt{T}(|| x_1 - x^\star || )}{2T} + \frac{L\sqrt{T}(|| x_1 - x^\star || )}{2T} \\
&= \frac{L || x_1 - x^\star|| }{\sqrt{T}}
\end{align}
$$


This recovers <mark style="background:skyblue" >Theorem 1</mark> directly: under convexity and $L$-Lipschitz continuity, the error shrinks with $T$ at a rate of $\mathcal{O}\left(\frac{1}{\sqrt{T}}\right)$.

### Side Note: Fixed Step Size vs. Adaptive Step Size

In many textbooks, papers, and blog posts, GD convergence is instead proved with a fixed step size $\gamma = \frac{1}{L}$. That derivation is mathematically clean and gives a faster $\mathcal{O}(\frac{1}{T})$ rate, though with a fixed step size the right-hand bound can leave a residual term that does not depend on $\frac{1}{T}$, meaning it does not guarantee approaching the exact minimum under these assumptions alone. Here, we trade some speed for a step size tuned to the initial distance $||x_1 - x^\star||$ and the horizon $T$.

**(Since proofs for the fixed-step-size case are widely available elsewhere, I omit them here.)**

## Afterwards...

The derivation above assumes only convexity and $L$-Lipschitz continuity. Adding stronger assumptions, such as $\beta$-smoothness or $\alpha$-strong convexity, changes the convergence rate substantially. I will derive those cases in upcoming posts.

To close, here is a summary table of GD convergence rates under different sets of assumptions.

<img class="post-image" src="{{ '/assets/img/24-07-24/convex_2.png' | relative_url }}" style="--post-image-width: 660px;" />

<br>

**$\star$ Thanks for reading! If you spot any errors or have suggestions, feel free to share your thoughts anytime.**​
