---
layout: distill
title: "[Theoretical Background] Convex Optimization 2"
date: 2024-08-15 00:00:00 +0000
description: >
  I am back with the second post on optimization. Last time, we looked at how Gradient Descent converges for $L$-Lipschitz convex functions. Here, we see how the convergence rate changes under a stronger assumption: $\beta$-smoothness.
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
  <meta name="twitter:title" content="[Theoretical Background] Convex Optimization 2">
  <meta name="twitter:description" content="I am back with the second post on optimization. Last time, we looked at how Gradient Descent converges for L-Lipschitz convex functions. Here, we see how the convergence rate changes under a stronger assumption: beta-smoothness.">
---

### $\star$ Recap [(Previous Post)](https://johnjaejunlee95.github.io/kr/Optimization_1/)

In the previous post, we proved the following convergence rate for a <mark style="background: orange">convex</mark>, $L$-Lipschitz function:

<mark style="background:skyblue" >Theorem</mark> Let $f$ be convex and $L$-Lipschitz continuous. Then gradient descent with $\gamma = \frac{\mid\mid x\_1 - x^\star\mid\mid}{L\sqrt{T}}$  satisfies:

$$f \left ( \frac{1}{T} \sum_{k=1}^T x_k  \right) - f(x^{\star}) \leq \frac{\mid\mid x_1 - x^\star \mid\mid L}{\sqrt{T}} \Rightarrow \mathcal{O}(\frac{1}{\sqrt{T}})$$

What happens when we impose a stronger assumption than $L$-Lipschitz continuity? Intuitively, optimization should converge faster. Let us check through the proof whether that holds for Gradient Descent.



### Before we begin...

Optimization theory studies convergence under a ladder of conditions (for simplicity, I will call all such conditions and constraints ***assumptions*** from here on). Stronger assumptions restrict the class of functions they apply to, but in return they yield tighter, faster convergence guarantees. Framing a problem with the right assumptions helps explain *why* an algorithm works well from a learning theory perspective. After $L$-Lipschitz continuity in the first post, we now turn to $\beta$-smoothness.

## Problem Formulation 2 <br> (Assumption: $\beta$ -Smooth)

$\beta$-smoothness is defined as follows:

<mark style="background:lightgreen" >Definition</mark> A continuously differentiable function $f$ is $\beta$-smooth if the gradient $\nabla f$ is $\beta$-Lipschitz:


$$
||  \nabla f(x) - \nabla f(y) ||  \leq \beta || x - y ||
$$


In short, the gradient of $f$ is itself $\beta$-Lipschitz. To see why this is a stronger condition than $L$-Lipschitz continuity, think back to high-school calculus.

$L$-Lipschitz continuity caps how fast the function $f$ itself can change (proportional to $L$). $\beta$-smoothness instead caps how fast the *derivative* of $f$ can change (proportional to $\beta$), effectively bounding its second derivative. In that sense, $\beta$-smoothness places a tighter regularity requirement on the function's curvature, so **$\beta$-smoothness can be treated as a stronger assumption.**

With that in mind, here is the convergence guarantee for Gradient Descent when $f$ is convex and $\beta$-smooth:

<mark style="background:skyblue" >Theorem 2:</mark> Let $f$ be convex and $\beta$-smooth on $\mathbb{R}^n$. Then, gradient descent with $\gamma = \frac{1}{\beta}$ satisfies


$$
f(x_T) - f(x^\star) \leq \frac{2\beta || x_1 - x^\star || ^2}{T-1}
$$


The proof follows a similar spirit to the $L$-Lipschitz case, with a few extra steps unlocked by smoothness.

### Proof:

We will need one standard consequence of $\beta$-smoothness:


$$
f(y)  \leq f(x) + \left< \nabla f(x) , y-x\right> + \frac{\beta}{2} || y - x ||^2
$$


For a twice-differentiable function $f$, this quadratic upper bound comes directly from a Taylor expansion. Since deriving it is not our focus here, I will leave the proof to this [link](https://angms.science/doc/CVX/CVX_betasmoothsandwich.pdf).

Starting from this bound, we can track how much a single Gradient Descent step reduces the objective:


$$
\begin{align}
  f(x_{t+1}) - f(x_t) &\leq \left< \nabla f(x_{t}) , x_{t+1} - x_t \right> + \frac{\beta}{2} || x_{t+1} - x_t||^2 \\
  &= \left< \nabla f(x_t) , -\gamma\nabla f(x_t) \right> + \frac{\beta}{2} ||-\gamma\nabla f(x_t)||^2 \\
  &= -\gamma ||\nabla f(x_t)||^2 + \frac{\beta}{2}*\gamma^2 ||\nabla f(x_t)||^2\\
  &= -\frac{1}{\beta} ||\nabla f(x_t)||^2 + \frac{1}{2\beta}||\nabla f(x_t)||^2 \;\; \text{where } \gamma = \frac{1}{\beta}\\
  &= -\frac{1}{2\beta}||\nabla f(x_t)||^2
  
\end{align}
$$



Just as in the $L$-Lipschitz proof, convexity gives $f(x_t) - f(x^\star) \leq \left< \nabla f(x_t) , x_t - x^\star \right>$.

Because our descent inequality above depends on $||\nabla f(x_t)||^2$, it helps to lower-bound that squared gradient norm in terms of the suboptimality $f(x_t) - f(x^\star)$. We can do this with the **Cauchy-Schwarz Inequality**:

 ($\star$ **Cauchy-Schwarz Inequality**: $\left< a,b \right> \leq \mid\mid a \mid\mid \cdot \mid\mid b \mid\mid $)


$$
\begin{align}
\left[f(x_t) - f(x^\star)\right]^2 &\leq \left| \left< \nabla f(x_t) , x_t - x^\star \right>\right|^2 \\
&\leq || \nabla f(x_t) ||^2 \cdot || x_t - x^\star ||^2 \\
\Rightarrow \frac{\left[f(x_t) - f(x^\star)\right]^2}{ || x_t - x^\star ||^2} &\leq || \nabla f(x_t) ||^2 
\end{align}
$$


Next, we want to plug this into the descent inequality for $f(x_{t+1}) - f(x_t)$ after subtracting $f(x^\star)$ from both sides. First, though, we need to see how the distance to the optimum $||x_t - x^\star||$ evolves from step $t$ to $t+1$:


$$
\begin{align}
    || x_{t+1} - x^\star ||^2 &= || x_t - \frac{1}{\beta} \nabla f(x_t) - x^\star ||^2 \\
    &= ||x_t -x^\star||^2 - \frac{2}{\beta} \underbrace{\left< \nabla f(x_t), x_t - x^\star \right>}_{\leq \frac{1}{\beta} ||\nabla f(x_t)||^2} +\frac{1}{\beta^2} ||\nabla f(x_t)||^2 \\
    &\leq ||x_t - x^\star||^2 \underbrace{- \frac{1}{\beta^2} ||\nabla f(x_t)||^2}_{\text{always decreases}} \\
    &\leq ||x_t - x^\star||^2 \underbrace{- \frac{1}{\beta^2}\frac{\left[f(x_t) - f(x^\star)\right]^2}{ || x_t - x^\star ||^2}}_{\text{smaller decreases}}
\end{align}
$$

With that property in hand, we can rewrite the objective progress in terms of the optimality gap $D_t = f(x_t) - f(x^\star)$:


$$
\begin{align}
    f(x_{t+1}) &\leq f(x_t) - \frac{1}{2\beta} ||\nabla f(x_t)||^2 \\
    f(x_{t+1}) - f(x^\star) = &\leq f(x_t) - f(x^\star) - \frac{1}{2\beta}||\nabla f(x_t)||^2 \\
    D_{t+1} &\leq D_t  - \frac{1}{2\beta}||\nabla f(x_t)||^2 \quad \text{where } D_{t+1} = f(x_{t+1}) - f(x^\star)\\
    D_{t+1} &\leq D_t - \frac{1}{2\beta}\cdot \frac{\left[f(x_t) - f(x^\star)\right]^2}{||x_t - x^\star ||^2} \\
    D_{t+1} &\leq D_t - \frac{1}{2\beta} \cdot \frac{D_t^2}{||x_t - x^\star ||^2}
\end{align}
$$



Dividing both sides by $D_t D_{T+1}$ gives:


$$
\begin{align}
    \frac{1}{D_{t}} - \frac{1}{D_{t+1}} &\leq - \frac{1}{2\beta||x_t - x^\star ||^2}\frac{D_t}{  D_{t+1}}
\end{align}
$$


We can simplify this bound using two observations:

1. Because $f(x_{t+1}) \leq f(x_t)$, we have ${D_t}/{D_{t+1}} = \left[f(x_t) - f(x^\star)\right] / \left[f(x_{t+1}) - f(x^\star)\right] \geq 1$.
2. Because the iterates move closer to the optimum (${x_t - x^\star} \leq x_1 - x^\star$), we have $1 /{\mid\mid x_t - x^\star \mid\mid^2} \geq 1 / {\mid\mid x_1 - x^\star \mid\mid^2}$.

Flipping the signs on both sides yields:


$$
\frac{1}{D_{t+1}} - \frac{1}{D_{t}} \geq \frac{1}{2\beta||x_1 - x^\star ||^2}
$$


Writing this out for $t = 1, \ldots, T-1$:


$$
\begin{align}
\frac{1}{D_{2}} - \frac{1}{D_{1}} &\geq \frac{1}{2\beta||x_1 - x^\star ||^2} \\
\frac{1}{D_{3}} - \frac{1}{D_{2}} &\geq \frac{1}{2\beta||x_1 - x^\star ||^2} \\
    &\;\;\vdots \\
\frac{1}{D_{T}} - \frac{1}{D_{T-1}} &\geq \frac{1}{2\beta||x_1 - x^\star ||^2} \\
\end{align}
$$


Summing these inequalities telescopes the left-hand side:



$$
\begin{align}
    \sum_{t=1}^{T-1} \left[\frac{1}{D_{t+1}} - \frac{1}{D_{t}} \right] &\geq \sum_{t=1}^{T-1} \left[\frac{1}{2\beta ||x_1 - x^\star ||^2}\right] \\
    \frac{1}{D_T} - \frac{1}{D_1} &\geq \frac{T-1}{2\beta ||x_1 - x^\star ||^2} \\
    \frac{1}{D_T} &\geq \frac{1}{D_1} + \frac{T-1}{2\beta ||x_1 - x^\star ||^2}
    \end{align}
$$


Using $\beta$-smoothness again at the minimizer $x^\star$, we can upper-bound the initial gap $D_1$:



$$
\begin{align}
    D_1 = f(x_1) - f(x^\star) &\leq \left< \nabla f(x^\star), x_1 - x^\star \right> + \frac{\beta}{2} ||x_1 - x^\star ||^2\\
    &\leq \frac{\beta}{2} ||x_1 - x^\star ||^2

\end{align}
$$

Because $x^\star$ is an unconstrained minimizer, its gradient vanishes ($\nabla f(x^\star) = 0$), which eliminates the inner-product term.



Substituting this bound back into the expression for $1/D_T$:


$$
\begin{align}
    \frac{1}{D_T} &\geq \frac{1}{D_1} + \frac{T-1}{2\beta ||x_1 - x^\star ||^2}\\
    \frac{1}{f(x_T) - f(x^\star)} &\geq \frac{1}{f(x_1) - f(x^\star)} + \frac{T-1}{2\beta ||x_1 - x^\star ||^2} \\
    \frac{1}{f(x_T) - f(x^\star)} &\geq \frac{2}{\beta ||x_1 - x^\star ||^2} + \frac{T-1}{2\beta ||x_1 - x^\star ||^2} \\
    \frac{1}{f(x_T) - f(x^\star)} &\geq \frac{T + 3}{2\beta||x_1 - x^\star ||^2}\\
    &\geq \frac{T -1}{2\beta||x_1 - x^\star ||^2}
\end{align}
$$


Relaxing the numerator to $T-1$ matches our summation range from $1$ to $T-1$ and keeps the final bound clean.

Finally, taking the reciprocal of both sides reverses the inequality and completes the proof:


$$
\begin{align}
    f(x_T) - f(x^\star) \leq \frac{2\beta || x_1 - x^\star || ^2}{T-1} \Rightarrow \mathcal{O} \left(\frac{\beta}{T}\right)
    \end{align}
$$


## Afterwards...

I tried to spell out each step of the derivation as clearly as possible, though as the assumptions piled up, the explanation got a little dense. I plan to keep refining the flow whenever I have time.

I will wrap up my convex optimization proofs here, since most of the remaining cases follow a very similar template. I will be back with a different topic in the next post.


**$\star$ Thanks for reading! If you spot any errors or have suggestions, feel free to share your thoughts anytime.**
