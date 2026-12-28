---
layout: distill
title: "[Conceptual Background] Neural Operator"
date: 2026-12-25 00:00:00 +0000
description: >
  In this post, I introduce Neural Operators from a function-space perspective, walk through the mathematical formulation and two representative architectures (DeepONet and FNO), and examine both hands-on experiments and real-world scientific applications.
authors:
  - name: Jae-Jun Lee
    affiliations:
      name: UNIST
bibliography: blogs.bib
comments: true
hidden: false
tags: [Neural Operator, Branch Network, Trunk Network, Fourier Transforms, DeepONet, FNO]
mathjax: true
_meta: >
  <meta name="twitter:card" content="summary">
  <meta name="twitter:title" content="[Conceptual Background] Neural Operator">
  <meta name="twitter:description" content="Understanding Neural Operators from a function-space perspective: mathematical formulation, DeepONet, FNO, hands-on experiments, and real-world scientific applications.">
---

*<mark>(This post was translated from the original Korean version with the assistance of Gemini Neon Extra High.)</mark>*


**TL;DR:** In this post, I go over what Neural Operators are, write down their mathematical formulation, and look at how DeepONet and FNO implement them in practice, followed by hands-on experiments and real-world applications.

## Opening

AI models have moved fast over the past few years, and they are no longer limited to everyday tools.
Teams at labs like OpenAI and Anthropic are now trying them on hard math problems such as the Navier-Stokes equations and the Riemann hypothesis, even using them to propose new theoretical ideas.
It is starting to feel like AI is reaching into foundational science itself.

Seeing that shift made me rethink what I want to study.
Working on architectures and training tricks on their own is still useful, but applying AI to real scientific problems and building the theory behind it feels much more urgent now.
That pushed me toward AI4Science, and once I started digging into the field, I finally sat down to learn Neural Operators properly instead of just knowing the name.

Since I was studying it anyway, I wrote up my notes here.
Below, I cover what Neural Operators are, how the problem is formulated, and how the two main architectures work in practice.

## The Blind Spot of Conventional Deep Learning

Before getting into Neural Operators, it helps to look at what standard deep learning models actually do.
As I wrote in earlier posts, a typical neural network is a black-box nonlinear function that maps a finite-dimensional vector to another finite-dimensional vector.
In classification, the output is a class probability or one-hot vector; in generation, it is pixels or tokens; in retrieval, it is an embedding vector.
Training is purely data-driven: we collect many finite-dimensional samples and fit statistical patterns to them.

That setup runs into trouble on physical and scientific problems.
Physical systems are not just collections of discrete vectors; they evolve continuously over space and time $t$ according to governing equations.
Take fluid dynamics under the Navier-Stokes equations (setting aside the recent proof-verification buzz).
Trying to learn time-evolving fluid motion with standard vector-based deep learning is hard for two reasons:

1. Because the physical phenomenon is continuous, a standard model has to discretize it onto a fixed grid of finite-dimensional vectors. Once trained on that grid, it breaks down when the spatial resolution or time step $\Delta t$ changes.
2. Generating ground-truth simulation data ($\mathbf{y}$) for every new initial condition or physical parameter and retraining from scratch gets computationally impractical very quickly.

To get around these two issues, we move from finite-dimensional vector maps to **`Neural Operators`**.

## What Is a Neural Operator?

Simply put, standard deep learning learns a **`vector-to-vector`** map between finite-dimensional Euclidean spaces, whereas a Neural Operator learns a **`function-to-function`** map between infinite-dimensional function spaces.

If the word *operator* sounds unfamiliar, just compare it with an ordinary *function*.
A function takes a number or vector and returns another number or vector.
An **operator takes an entire function as input and returns a new function as output**.
Differentiation ($\frac{d}{dx}$), integration ($\int$), and the Fourier transform are all operators.

Partial differential equations (PDEs) make this concrete.
Given an input function $a(x)$ representing an initial condition or physical coefficient field, the mapping that produces the solution function $u(x)$ at a later time $t$ is itself an operator.
A Neural Operator approximates this mapping with a neural network:

$$
a(x) \;\xrightarrow{\;\mathcal{G}_\theta\;}\; u(x)
$$

Because the model is defined over function spaces rather than fixed-size grid vectors, the same parameters can handle different spatial resolutions or time steps (discretization-invariance) and predict solutions for new initial conditions without re-running an expensive numerical solver.

### Formulation of Neural Operator

Now let us write down the operator-learning setup formally.
The notation and problem setting below follow [Neural Operator: Learning Maps Between Function Spaces With Applications to PDEs](https://www.jmlr.org/papers/volume24/21-1524/21-1524.pdf).

#### Notation

To work with infinite-dimensional function spaces, we use the following notation:

- $D \subset \mathbb{R}^d$, $D' \subset \mathbb{R}^{d'}$: bounded open domains on which the input and output functions are defined (in many PDE settings, $D = D'$).
- $\mathcal{A} = \mathcal{A}(D; \mathbb{R}^{d_a})$: infinite-dimensional Banach space containing the input functions $a : D \to \mathbb{R}^{d_a}$.
- $\mathcal{U} = \mathcal{U}(D'; \mathbb{R}^{d_u})$: infinite-dimensional Banach space containing the output functions $u : D' \to \mathbb{R}^{d_u}$.
- $\mathcal{G}^\dagger : \mathcal{A} \to \mathcal{U}$: the target (typically nonlinear) operator to approximate, such as the PDE solution operator mapping $a$ to $u$.
- $\mathcal{G}_\theta : \mathcal{A} \to \mathcal{U}$: the Neural Operator parameterized by a finite-dimensional vector $\theta \in \Theta \subset \mathbb{R}^p$.
- $\mu$: a probability measure supported on the input function space $\mathcal{A}$.

In plain terms: an input function $a \in \mathcal{A}$ on domain $D$ is drawn from $\mu$, and the true physical operator $\mathcal{G}^\dagger$ maps it to an output function $u \in \mathcal{U}$ on $D'$.
Our model $\mathcal{G}_\theta$ tries to approximate $\mathcal{G}^\dagger$ using only a finite-dimensional parameter vector $\theta$.

As a brief reminder, a [Banach space](https://en.wikipedia.org/wiki/Banach_space) is a **complete normed vector space**: it has a norm to measure distances and magnitudes, and every Cauchy sequence converges to a limit inside the space (for example, $L^p$ spaces).
Just as Euclidean norms in $\mathbb{R}^d$ let us define losses and run optimization, Banach spaces ensure that errors and convergence between functions stay well-defined in infinite dimensions.

#### Problem Setting

Next is the optimization objective for learning $\mathcal{G}_\theta$.
Suppose we observe $N$ input-output function pairs generated by $\mathcal{G}^\dagger$:

$$
\{(a_j, u_j)\}_{j=1}^{N}, \qquad a_j \sim \mu \;\text{(i.i.d.)}, \qquad u_j = \mathcal{G}^\dagger(a_j)
$$

Let $C : \mathcal{U} \times \mathcal{U} \to \mathbb{R}$ be a cost functional measuring the error between two output functions (such as the relative $L^2$ error).
Ideally, we want parameters $\theta$ that minimize the expected risk under $\mu$:

$$
\min_{\theta \in \Theta} \; \mathbb{E}_{a \sim \mu} \left[ C\big(\mathcal{G}_\theta(a), \, \mathcal{G}^\dagger(a)\big) \right]
$$

Since $\mu$ is unknown and we only have the finite dataset $\{(a_j, u_j)\}_{j=1}^{N}$, we approximate this objective with Empirical Risk Minimization (ERM), just like in standard deep learning:

$$
\min_{\theta \in \Theta} \; \frac{1}{N} \sum_{j=1}^{N} C\big(\mathcal{G}_\theta(a_j), \, u_j\big)
$$

The formula looks the same as standard supervised learning.
The difference is what goes in and comes out: **each $a_j$ and $u_j$ is an infinite-dimensional function, not a fixed-length vector.**

#### Discretization

One practical catch shows up immediately.
Even though $\mathcal{A}$ and $\mathcal{U}$ are infinite-dimensional in theory, a computer cannot store an entire continuous function in memory.
In practice, we only observe point evaluations on a finite grid or mesh:

- Input observations for $a_j$: point evaluations $\{a_j(x_k)\}_{k=1}^{n}$ on a finite set $D_j = \{x_1, \ldots, x_n\} \subset D$.
- Output observations for $u_j$: point evaluations $\{u_j(y_k)\}_{k=1}^{m}$ on a finite set $D'_j = \{y_1, \ldots, y_m\} \subset D'$.

What matters here is that **the discretization does not have to match across samples, nor between training and inference**.
Because $\mathcal{G}_\theta$ is defined on function spaces $\mathcal{A} \to \mathcal{U}$, the same parameters $\theta$ should give consistent outputs across different grid sizes $n$, a property called **`Discretization-Invariance`**.

Normalizing the domain to $[0, 1]$ makes this easy to see.
Changing the resolution only changes how finely we partition the same $[0, 1]$ interval (spacing $1/64$ with 64 points vs. $1/256$ with 256 points).
Since the underlying continuous function on $[0, 1]$ has not changed, $\mathcal{G}_\theta$ should behave consistently regardless of how finely we sample it.

## How to Implement a Neural Operator?

We have defined $\mathcal{G}_\theta$ as a map between infinite-dimensional function spaces, so how do we actually build it with finite-dimensional neural networks?
On hardware, the model still holds finite parameters $\theta$ and takes discretized grid values, yet it needs to act like an operator instead of locking itself to one grid resolution.

Two main approaches are used in practice:

1. **`Branch-Trunk approach`** (e.g., DeepONet): Use one network (Branch) for the input function $a$ and another (Trunk) for the output query coordinate $y$, then take their inner product. This design is motivated by the Universal Approximation Theorem for Operators.
2. **`Iterative Kernel Integral approach`** (e.g., FNO): Replace the discrete matrix multiplication ($\sum_j W_{ij} v_j$) in an MLP layer with a continuous kernel integral operator ($\int \kappa(x, y) v(y)\,dy$) and stack multiple layers. This is the general Neural Operator framework in [Kovachki et al.](https://www.jmlr.org/papers/volume24/21-1524/21-1524.pdf), with the [Fourier Neural Operator (FNO)](https://arxiv.org/abs/2010.08895) as its best-known implementation.

Below, I walk through each approach via DeepONet and FNO.

### Branch-Trunk Approach (Case: DeepONet)

> First, let us look at the Branch-Trunk approach through [DeepONet](https://arxiv.org/abs/1910.03193).

We want to map an input function $a$ to an output function $u = \mathcal{G}(a)$.
When we actually evaluate the output, what we want is **its value at a specific query point $y \in D'$**, namely $\mathcal{G}(a)(y)$.
That depends on two very different inputs: *"Which input function $a$ was given?"* and *"At which location $y$ do we want the output value?"*

Instead of feeding both into a single mixed network, DeepONet splits them into two sub-networks, a **`Branch Net`** and a **`Trunk Net`**, and combines their outputs at the end.

#### Preliminary: Universal Approximation Theorem for Operators

Before jumping into the architecture, why is taking the inner product of two networks enough to approximate any continuous nonlinear operator?
Chen and Chen proved this back in 1995 with the **Universal Approximation Theorem for Operators**, which DeepONet builds on.
*(The original paper calls the input function $u$; I write $a$ here to stay consistent with our notation above.)*

> **Theorem (Universal Approximation Theorem for Operators, Chen & Chen, 1995):**
> Suppose that $\sigma$ is a continuous non-polynomial function, $X$ is a Banach space, $K_1 \subset X$ and $K_2 \subset \mathbb{R}^d$ are two compact sets in $X$ and $\mathbb{R}^d$, respectively, $V$ is a compact set in $C(K_1)$, and $\mathcal{G}$ is a nonlinear continuous operator mapping $V$ into $C(K_2)$. Then, for any $\epsilon > 0$, there exist positive integers $n, p, m$, constants $c_i^k, \xi_{ij}^k, \theta_i^k, \zeta_k \in \mathbb{R}$, $w_k \in \mathbb{R}^d$, and $x_j \in K_1$ ($i=1,\ldots,n$, $k=1,\ldots,p$, $j=1,\ldots,m$) such that
>
> $$
> \left\lvert \mathcal{G}(a)(y) - \sum_{k=1}^{p} \underbrace{\sum_{i=1}^{n} c_i^k \, \sigma\!\left(\sum_{j=1}^{m} \xi_{ij}^k a(x_j) + \theta_i^k\right)}_{\text{Branch}} \underbrace{\sigma\!\left(w_k \cdot y + \zeta_k\right)}_{\text{Trunk}} \right\rvert < \epsilon
> $$
>
> holds for all $a \in V$ and $y \in K_2$.

***Proof sketch:***
*(For the full formal proof, see the [original paper](https://ieeexplore.ieee.org/document/392253); here we trace only the core argument.*
*If you prefer to skip the derivation, feel free to jump straight to the intuition summary below.)*

Since $V$ is compact and $\mathcal{G}$ is continuous, the image set $\mathcal{G}(V) \subset C(K_2)$ is also compact.
Consequently, for *every* $a \in V$, the output function $\mathcal{G}(a)(y)$ can be approximated by a linear combination of $p$ shared basis functions $\sigma(w_k \cdot y + \zeta_k)$ that depend only on the query coordinate $y$.
This component corresponds directly to the Trunk Network:

$$
\left\lvert \mathcal{G}(a)(y) - \sum_{k=1}^{p} c_k(a)\, \sigma(w_k \cdot y + \zeta_k) \right\rvert < \frac{\epsilon}{2}
$$

Here, each coefficient $c_k(a)$ is a continuous functional mapping the input function $a \in V$ to a real scalar.
By the compactness of $V$, evaluating $a$ at a finite set of sensor locations $[a(x_1), \ldots, a(x_m)] \in \mathbb{R}^m$ captures enough information to approximate $c_k(a)$.
Applying the classical **Universal Approximation Theorem for Functions** yields a single-hidden-layer MLP $\hat{c}_k(a)$ that acts as the Branch Network:

$$
\left\lvert c_k(a) - \hat{c}_k(a) \right\rvert < \delta, \qquad \text{where } \hat{c}_k(a) = \sum_{i=1}^{n} c_i^k \, \sigma\!\left(\sum_{j=1}^{m} \xi_{ij}^k a(x_j) + \theta_i^k\right)
$$

Finally, because $K_2$ is compact and $\sigma$ is continuous, the Trunk terms are uniformly bounded by $\lvert \sigma(w_k \cdot y + \zeta_k) \rvert \le M$.
Choosing the Branch approximation tolerance $\delta < \frac{\epsilon}{2 p M}$ and applying the triangle inequality bounds the total error:

$$
\begin{aligned}
\left\lvert \mathcal{G}(a)(y) - \sum_{k=1}^{p} \hat{c}_k(a)\, \sigma(w_k \cdot y + \zeta_k) \right\rvert & \le \left\lvert \mathcal{G}(a)(y) - \sum_{k=1}^{p} c_k(a)\, \sigma(w_k \cdot y + \zeta_k) \right\rvert \\
& \qquad + \sum_{k=1}^{p} \left\lvert c_k(a) - \hat{c}_k(a) \right\rvert \left\lvert \sigma(w_k \cdot y + \zeta_k) \right\rvert \\
& < \frac{\epsilon}{2} + p M \delta < \epsilon \qquad \Box
\end{aligned}
$$

---

The takeaway is that **an inner product between a Branch network and a Trunk network can approximate any continuous nonlinear operator to arbitrary accuracy** under these compactness conditions.
Just like writing a vector in linear algebra as a linear combination of $p$ basis vectors, the Trunk Network builds $p$ basis functions for the output space, and the Branch Network predicts the input-dependent weights $b_k(a)$ that combine them.
The theorem only guarantees existence for shallow (*1-layer*) networks, so DeepONet replaces both with deep networks to make training practical on harder problems.

*(Strictly speaking, these $p$ outputs are not forced to be orthogonal or linearly independent like a formal algebraic basis, though people commonly interpret them as learned basis functions for the output space.)*

#### DeepONet

Denoting the two deep sub-networks as the Branch Net and Trunk Net, DeepONet computes its prediction as:

$$
\mathcal{G}_\theta(a)(y) = \sum_{k=1}^{p} b_k\big(a(x_1), \ldots, a(x_m)\big)\, t_k(y) + b_0
$$

*(Although the scalar bias $b_0 \in \mathbb{R}$ is not required by the theorem, adding it improves generalization in practice.)*

- **`Branch Net`**: Takes the input function $a$ evaluated at $m$ fixed sensor locations $\{x_1, \ldots, x_m\} \subset D$, forming $[a(x_1), \ldots, a(x_m)] \in \mathbb{R}^m$, and outputs a $p$-dimensional coefficient vector $\mathbf{b} = [b_1, \ldots, b_p]^\top \in \mathbb{R}^p$. Depending on the input structure, the Branch Net can be an MLP, CNN, ResNet, or other backbone.
- **`Trunk Net`**: Takes any continuous query coordinate $y \in D'$ and outputs a $p$-dimensional basis vector $\mathbf{t}(y) = [t_1(y), \ldots, t_p(y)]^\top \in \mathbb{R}^p$ (typically implemented as an MLP).
- **`Inner Product`**: Takes the dot product of $\mathbf{b}$ and $\mathbf{t}(y)$, plus the bias $b_0$, to yield $\mathcal{G}_\theta(a)(y)$.

![Stacked and Unstacked DeepONet Architecture]({{ '/assets/img/26-12-25/paper_figures/deeponet_architecture.png' | relative_url }}){: .post-image}

<center><b>Figure 1. Stacked and Unstacked DeepONet Architecture (from <a href="https://arxiv.org/abs/1910.03193">DeepONet</a>)</b></center>
&nbsp;

One nice property of DeepONet is that **the Trunk Net learns the $p$ basis functions $t_1(y), \ldots, t_p(y)$ directly from data** to fit the output space $\mathcal{U}$ of the PDE.
When a new input function $a$ comes in, the Branch Net only has to predict the mixing weights $b_1(a), \ldots, b_p(a)$ to assemble the solution.

The catch is also obvious: **the Branch Net requires inputs evaluated at the exact same $m$ fixed sensor locations $\{x_1, \ldots, x_m\}$ used during training.**
So while the output side is grid-free, the input side is still tied to a fixed sensor layout and input dimension.

### Kernel Integral Operator (Case: FNO)

> Next, let us look at the Kernel Integral Operator approach through [Fourier Neural Operator (FNO)](https://arxiv.org/abs/2010.08895).

In DeepONet, the output coordinate $y$ is grid-free, but the input is still tied to fixed sensors.
Why do standard neural networks get stuck on one grid size in the first place?
At each layer, MLPs and linear layers use finite-dimensional matrix multiplication ($\sum_j W_{ij} v_j$), whose weight dimensions depend directly on the grid size.

Kernel Integral Operators replace that discrete sum with a continuous integral, $\int_D \kappa(x, y)\,v(y)\,dy$.
*(From a physics angle, this is familiar too: the solution of a linear PDE can be written as a Green's function integral, $u(x) = \int_D G(x, y)\,f(y)\,dy$.)*
Instead of splitting input and output into Branch and Trunk networks, we replace each layer itself with a function-space **`Kernel Integral Operator`** and **stack them sequentially**.

#### Preliminary: Iterative Kernel Integral Operator

Before getting into FNO, let us look at the general Kernel Integral architecture from the [original Neural Operator paper](https://www.jmlr.org/papers/volume24/21-1524/21-1524.pdf).
The overall layout is surprisingly close to an ordinary deep neural network.
Standard networks use sums (matrix multiplications) only because they act on finite-dimensional vectors; when we move to continuous functions, the layer composition stays the same and the linear mixing turns into an integral:

$$
\mathcal{G}_\theta := \mathcal{Q} \circ \left(\mathcal{L}_T \circ \cdots \circ \mathcal{L}_1 \right) \circ \mathcal{P}
$$

- **`Lifting`** ($\mathcal{P}$): A pointwise local map (usually a shallow MLP or linear layer) that lifts $a(x) \in \mathbb{R}^{d_a}$ into a higher-dimensional latent channel space $v_0(x) \in \mathbb{R}^{d_v}$, like an input embedding or stem layer.
- **`Iterative Kernel Integral Layers`** ($\mathcal{L}_1, \ldots, \mathcal{L}_T$): The blocks that update $v_0 \mapsto v_1 \mapsto \cdots \mapsto v_T$, like backbone blocks in a standard network.
- **`Projection`** ($\mathcal{Q}$): A pointwise local map projecting $v_T(x) \in \mathbb{R}^{d_v}$ back to the target output dimension $u(x) \in \mathbb{R}^{d_u}$, like a final output head.

The main piece is the Iterative Kernel Integral Layer $\mathcal{L}\_t$.
Generalizing an MLP layer $v\_{t+1} = \sigma(W v_t + b)$ to function space gives:

$$
v_{t+1}(x) = \sigma\!\left( W v_t(x) + (\mathcal{K}_\phi v_t)(x) \right), \qquad \forall x \in D
$$

- **`Local path`** ($W v_t(x)$): A pointwise linear map mixing channels at each coordinate $x$, similar to a skip connection or $1 \times 1$ convolution.
- **`Non-local path`** ($(\mathcal{K}_\phi v_t)(x)$): A Kernel Integral Operator pulling in information across the whole domain $D$:

$$
(\mathcal{K}_\phi v_t)(x) := \int_D \kappa_\phi(x, y)\, v_t(y)\, dy
$$

Notice that **the kernel $\kappa_\phi(x, y)$ is parameterized over continuous coordinates $(x, y)$ rather than discrete grid indices**.
Given any grid resolution, we can approximate the integral numerically via quadrature on that grid, giving **discretization-invariance on both the input and output sides**.

There is a big computational problem, though.
With $N$ grid points in $D$, evaluating $\kappa_\phi(x, y)$ over all pairs $(x, y)$ costs **$O(N^2)$ per layer**, much like standard self-attention in LLMs.
Especially when FNO came out (before modern LLM kernel optimizations were common, when A100-class GPUs were top of the line), speeding up that $O(N^2)$ integral was essential.
The **`Fourier Neural Operator (FNO)`** is one of the main ways to solve that cost.

#### FNO (Fourier Neural Operator)

FNO resolves the $O(N^2)$ bottleneck by shifting the Kernel Integral Operator into the **frequency (Fourier) domain**.
Its design rests on three steps: **Convolutional Parameterization**, **Fourier Transform (FFT)**, and **Mode Truncation**.

**1. Translation-Invariant Kernel → Convolution**

First, assume the kernel depends only on the relative displacement $(x - y)$ rather than absolute positions, i.e., $\kappa_\phi(x, y) = \kappa_\phi(x - y)$.
Under this assumption, the integral operator becomes a **convolution**:

$$
(\mathcal{K}_\phi v_t)(x) = \int_D \kappa_\phi(x - y)\, v_t(y)\, dy = (\kappa_\phi * v_t)(x)
$$

**2. Convolution Theorem + FFT ($O(N^2) \to O(N \log N)$)**

By the **Convolution Theorem**, convolution in the spatial domain is equivalent to pointwise multiplication in the Fourier (frequency) domain:

$$
\mathcal{F}(\mathcal{K}_\phi v_t) = \mathcal{F}(\kappa_\phi) \cdot \mathcal{F}(v_t)
$$

Rather than learning $\kappa_\phi$ in physical space and transforming it at every forward pass, FNO **parameterizes $\mathcal{F}(\kappa_\phi)$ directly in frequency space as a learnable complex weight tensor $R_\phi$**.
Applying the inverse Fourier transform ($\mathcal{F}^{-1}$) returns the output to the spatial domain:

$$
(\mathcal{K}_\phi v_t)(x) = \mathcal{F}^{-1}\!\Big( R_\phi \cdot (\mathcal{F} v_t) \Big)(x)
$$

Implementing $\mathcal{F}$ and $\mathcal{F}^{-1}$ with the **Fast Fourier Transform (FFT)** reduces the per-layer integral complexity from $O(N^2)$ to **$O(N \log N)$**.

**3. Mode Truncation ($k_{\max}$) → Discretization-Invariance**

Finally, FNO retains only the **lowest $k_{\max}$ frequency modes** and truncates higher-frequency modes before multiplying by $R_\phi$ (**`Mode Truncation`**).
*(Empirically, the dominant macroscopic structure of PDE solutions lives in low-frequency modes, whereas higher modes often contain noise or yield diminishing returns per parameter.)*

Combining all three steps gives the complete **`Fourier Layer`**:

$$
v_{t+1}(x) = \sigma\!\left( W v_t(x) + \mathcal{F}^{-1}\!\Big( R_\phi \cdot (\mathcal{F} v_t) \Big)(x) \right)
$$

- **`Spectral path`** ($\mathcal{F}^{-1}(R_\phi \cdot \mathcal{F} v_t)$): Captures global interactions across the entire domain in $O(N \log N)$ using the lowest $k_{\max}$ Fourier modes.
- **`Local path`** ($W v_t(x)$): Complements the truncated spectral path by preserving high-frequency details and non-periodic boundary behavior *(together with the nonlinearity $\sigma$, stacking layers naturally reconstructs finer high-frequency structure)*.

![Full Architecture of Fourier Neural Operator and Fourier Layer]({{ '/assets/img/26-12-25/paper_figures/fno_architecture.png' | relative_url }}){: .post-image}

<center><b>Figure 2. Full Architecture of Fourier Neural Operator and Fourier Layer (from <a href="https://arxiv.org/abs/2010.08895">FNO</a>)</b></center>
&nbsp;

That also explains why FNO supports **`Zero-Shot Super-Resolution`**.
The shape of $R_\phi$ depends **only on the fixed mode cutoff $k_{\max}$ and channel width $d_v$, not on the grid size $N$**, so weights trained on a coarse $64 \times 64$ grid run directly on a $256 \times 256$ grid with no shape mismatch or fine-tuning.
And unlike standard CNNs that use small local kernels and need many layers to see across the image, a single Fourier layer has a **global receptive field** over the entire domain.

There is a trade-off here too.
Because FNO relies on FFT, the vanilla version works best on **uniform (regular) grids with periodic boundary conditions**.
*On irregular meshes like aircraft wings or car bodies, standard FFT-based FNO cannot be applied directly without extra geometric mappings.*

## Experiments & Applications

Many blog posts repeat the same 1D toy benchmarks, which gets a bit stale.
Here, I pair two small **Hands-on Experiments** (written together with Gemini to test the specific properties of DeepONet and FNO) with figures from large-scale scientific papers.

### Hands-on Experiments

#### DeepONet: 2D Annular Domain & Learned Basis

For DeepONet, we test steady-state heat conduction (the Laplace PDE, $\nabla^2 u = 0$) on a **2D annulus (a hollow ring, $r \in [0.4, 1.0]$)**.
Like a blood-vessel cross-section or pipe wall, this is an *irregular non-rectangular geometry* where vanilla Cartesian FFT does not apply directly, so it is a clean test of DeepONet's coordinate-based Trunk Net.

- **Input function ($a(\theta)$):** A random smooth boundary temperature profile on the inner wall ($r = 0.4$), with the outer wall ($r = 1.0$) fixed at $u = 0$.
- **Branch Net input:** Point evaluations $[a(\theta_1), \ldots, a(\theta_{48})]$ at $m = 48$ fixed sensors along the inner wall.
- **Trunk Net input:** Arbitrary continuous coordinates $(x, y)$ inside the ring.
- **Training vs. evaluation:** Each training function is observed at only **120 randomly scattered points**; at test time, we evaluate on a **10,800-point dense mesh** covering the whole annulus. *(Download the notebook here: <a href="{{ '/assets/img/26-12-25/DeepONet.ipynb' | relative_url }}" download>DeepONet.ipynb</a>.)*

![DeepONet prediction on 2D annular domain]({{ '/assets/img/26-12-25/deeponet_annulus_prediction.png' | relative_url }}){: .post-image}

<center><b>Figure 3. DeepONet on a 2D Annular Domain (Trained on 120 Scattered Points, Evaluated on 10,800 Dense Points)</b></center>
&nbsp;

In Figure 3, even though DeepONet sees only 120 scattered points per training function, it reconstructs the 10,800-point dense field with a relative $L^2$ error of 3.31%.
Because the Trunk Net takes continuous coordinates $(x, y)$ instead of grid indices, *we can query the solution at any location and resolution even on an irregular domain*.

We can also check whether the **Trunk Net actually learns basis functions $t_k(y)$ from data**.
Sorting the learned basis functions by their average Branch coefficient magnitude $\lvert b_k(a) \rvert$ on the test set and plotting the top 6 fields $t_k(x, y)$ gives Figure 4.

![Top-6 learned Trunk Net basis functions]({{ '/assets/img/26-12-25/deeponet_trunk_basis.png' | relative_url }}){: .post-image}

<center><b>Figure 4. Top-6 Learned Trunk Net Basis Functions on the 2D Annular Domain</b></center>
&nbsp;

Without prescribing analytical polynomials or Fourier harmonics, the **Trunk Net picks up smooth angular and radial modes directly from the data**.
For a new boundary condition $a$, the Branch Net just predicts the weights $b_k(a)$ to linearly combine those modes.
It is a nice visual check that the model is learning structure over the output function space rather than memorizing isolated points.

#### FNO: 2D Navier-Stokes & Zero-Shot Super-Resolution

Next is the **2D Navier-Stokes vorticity equation** from the Opening, simulated on a periodic $[0, 1]^2$ grid, where we compare FNO's discretization-invariance against a standard local-kernel 2D CNN baseline.

- **Task:** Predict the vorticity field $w(x, T)$ at time $T$ from an initial vorticity field $w_0(x)$.
- **Training resolution:** Both FNO and the 2D CNN baseline are trained **only on coarse $32 \times 32$ grids**.
- **Evaluation resolutions:** Both are evaluated zero-shot (no fine-tuning) at **$32 \times 32$**, **$64 \times 64$ (2x)**, and **$128 \times 128$ (4x)**. *(Notebook download: <a href="{{ '/assets/img/26-12-25/FNO.ipynb' | relative_url }}" download>FNO.ipynb</a>.)*

![FNO zero-shot super-resolution on 2D Navier-Stokes]({{ '/assets/img/26-12-25/fno_navier_stokes_superres.png' | relative_url }}){: .post-image}

<center><b>Figure 5. FNO on 2D Navier-Stokes Vorticity (32x32 Train to 128x128 Zero-Shot Super-Resolution)</b></center>
&nbsp;

In Figure 5, an FNO trained only at $32 \times 32$ (9.96% relative $L^2$ error) moves to a 4x finer $128 \times 128$ grid with almost no accuracy drop (10.25% relative $L^2$ error).
Because $R_\phi$ depends only on the mode cutoff $k_{\max}$ and not on the grid size $N$, *the same weights run cleanly across resolutions*.

Figure 6 compares FNO against the 2D CNN baseline across all three resolutions.

![FNO vs 2D CNN across resolutions]({{ '/assets/img/26-12-25/fno_vs_cnn_resolution.png' | relative_url }}){: .post-image}

<center><b>Figure 6. FNO vs. Standard 2D CNN Across Resolutions (32x32, 64x64, and 128x128)</b></center>
&nbsp;

FNO stays nearly flat across resolutions (9.96% at $32 \times 32$, 10.12% at $64 \times 64$, and 10.25% at $128 \times 128$), while the 2D CNN degrades sharply as the grid gets finer, jumping from 32.65% at $32 \times 32$ to 48.07% at $64 \times 64$ and 58.27% at $128 \times 128$.
The reason is simple: a $3 \times 3$ convolutional kernel is tied to pixel counts rather than physical coordinates, so quadrupling the resolution shrinks its physical receptive field over $[0, 1]^2$.
*This shows the grid-dependence problem from earlier in action, and why FNO's frequency-domain parameterization avoids it.*

### Real-World Applications

Those two experiments are small enough to run locally, and the same architectural differences show up in large-scale scientific applications.
Below are four paper results showing where FNO and DeepONet tend to get used.

#### FNO Family: Regular Grids and Global Interactions

**1. Global Weather Forecasting: [FourCastNet](https://arxiv.org/abs/2202.11214)**

Global atmospheric dynamics live on a regular $0.25^\circ$ latitude-longitude grid with long-range interactions across the globe.
**FourCastNet** combines FNO with a Transformer-style token mixer (**AFNO, Adaptive Fourier Neural Operator**) to run a week-long global weather forecast in under two seconds, orders of magnitude faster than supercomputer-based numerical weather prediction (ECMWF IFS).

![FourCastNet global wind speed forecast]({{ '/assets/img/26-12-25/paper_figures/fourcastnet_typhoon_mangkhut.png' | relative_url }}){: .post-image}

<center><b>Figure 7. FourCastNet 96-Hour Global Wind Speed Forecast: Typhoon Mangkhut and Hurricanes Florence, Isaac, and Helene (from <a href="https://arxiv.org/abs/2202.11214">FourCastNet</a>)</b></center>
&nbsp;

In Figure 7, FourCastNet tracks both global wind patterns and local extreme events (Typhoon Mangkhut and Hurricanes Florence, Isaac, and Helene) at a 96-hour lead time close to the ground-truth observations.
Because one forecast takes under two seconds, it makes large ensemble forecasts of thousands of members feasible, which would be far too expensive with standard numerical solvers.

**2. Subsurface $\text{CO}_2$ Geological Storage: [U-FNO](https://arxiv.org/abs/2109.03697)**

In carbon capture and storage (CCS), engineers need to predict how injected $\text{CO}_2$ spreads and builds pressure through porous underground rock over decades (multiphase flow).
**U-FNO** adds a U-Net path to Fourier layers to speed up 30-year reservoir simulations by orders of magnitude compared with classical numerical simulators.

![U-FNO vs CNN for 30-year CO2 storage]({{ '/assets/img/26-12-25/paper_figures/ufno_co2_vs_cnn.jpg' | relative_url }}){: .post-image}

<center><b>Figure 8. 30-Year Underground CO2 Gas Saturation Prediction: U-FNO vs. CNN (from <a href="https://arxiv.org/abs/2109.03697">U-FNO</a>)</b></center>
&nbsp;

Just like our hands-on comparison, Figure 8 shows that a standard CNN builds up noticeable errors along plume boundaries, while **U-FNO tracks long-horizon multiphase $\text{CO}_2$ saturation accurately ($R^2 = 0.9988$)**.

#### DeepONet Family: Irregular Geometries and Multi-Physics

**1. Aortic Dissection Tissue Damage: [Aortic Dissection DeepONet](https://arxiv.org/abs/2108.11985)**

Biological tissues like arterial walls have complex 3D microstructures and irregular geometries where regular-grid FFT does not fit well.
In [Yin et al.](https://arxiv.org/abs/2108.11985), DeepONet maps patient-specific arterial microstructure distributions to progressive intramural damage and displacement fields under rising blood pressure.

![Aortic dissection modeled by DeepONet]({{ '/assets/img/26-12-25/paper_figures/deeponet_aortic_dissection_setup.png' | relative_url }}){: .post-image}

<center><b>Figure 9. Progressive Intramural Damage and Displacement in Aortic Dissection Modeled by DeepONet (from <a href="https://arxiv.org/abs/2108.11985">Aortic Dissection DeepONet</a>)</b></center>
&nbsp;

Just as in our 2D annulus test, **querying arbitrary spatial coordinates directly through the Trunk Net** lets DeepONet approximate expensive finite-element (FEM) simulations on irregular biological domains.

**2. Hypersonic Shockwaves and Finite-Rate Chemistry: [DeepM&Mnet](https://arxiv.org/abs/2011.03349)**

DeepONet also extends to coupled *multi-physics* problems beyond a single PDE.
Behind a hypersonic normal shockwave, extreme temperatures cause air to dissociate, coupling fluid dynamics (velocity $U$, temperature $T$) directly with finite-rate chemical species ($\rho_N, \rho_O, \rho_{NO}, \rho_{N_2}, \rho_{O_2}$).

![DeepM&Mnet schematic for hypersonics]({{ '/assets/img/26-12-25/paper_figures/deeponet_hypersonics_schematic.png' | relative_url }}){: .post-image}

<center><b>Figure 10. DeepM&Mnet: Combining Pre-trained DeepONet Building Blocks for Coupled Hypersonic Flow and Chemistry (from <a href="https://arxiv.org/abs/2011.03349">DeepM&Mnet</a>)</b></center>
&nbsp;

In Figure 10, **plugging multiple pre-trained DeepONets together like modular building blocks** lets the model reconstruct the coupled flow field and chemical species distributions from sparse sensor measurements, far faster than traditional CFD.

Putting these examples together: *FNO variants fit large regular grids with global interactions, while DeepONet variants fit irregular geometries, sparse sensors, and modular multi-physics setups.*

## Conclusion

### Wrap-Up (Summarized with Gemini!)

In this post, we moved from the standard **`vector-to-vector`** view of deep learning to **`Neural Operators`** that learn mappings between infinite-dimensional function spaces (**`function-to-function`**), comparing DeepONet and FNO.

| Aspect | DeepONet (Branch-Trunk) | FNO (Kernel Integral) |
|---|---|---|
| **Core mechanism** | Inner product of Branch coefficients and Trunk learned basis functions | Kernel integral replaced by Fourier-domain multiplication via FFT |
| **Input grid flexibility** | Fixed to training sensor locations | Resolution-invariant (supports zero-shot super-resolution) |
| **Output query flexibility** | Grid-free across arbitrary continuous coordinates $y$ | Resolution-invariant (assumes regular grids) |
| **Best-suited problems** | Irregular meshes, sparse sensors, coupled multi-physics | Large regular grids with strong global interactions (fluid/weather) |

The main idea behind Neural Operators is more than building a faster PDE surrogate.
Instead of throwing ever more data at finite-dimensional vector models, **it changes the architecture itself to match the function-space structure of the problem**.

### Final Remarks

Studying Neural Operators reinforced something I have been feeling more and more lately: AI is not a one-click magic button.
**Formulating the problem properly and matching the model to the mathematical and physical structure of the domain** matters much more.
Model performance will keep improving, of course, but solving real scientific problems still starts with framing the problem right rather than treating data as a black box.

I am still fairly new to this area, so parts of my explanation may be rough or incomplete.
If you catch any mistakes in the concepts or equations, or have another angle on this, I would be happy to hear from you. 😀😀

*Thank you for reading this long post!*

---

## References

- Kovachki, Nikola, et al. "Neural Operator: Learning Maps Between Function Spaces With Applications to PDEs." *JMLR* (2023). ([Paper](https://www.jmlr.org/papers/volume24/21-1524/21-1524.pdf))
- Chen, Tianping, and Hong Chen. "Universal Approximation to Nonlinear Operators by Neural Networks with Arbitrary Activation Functions and Its Application to Dynamical Systems." *IEEE Transactions on Neural Networks* (1995). ([Paper](https://ieeexplore.ieee.org/document/392253))
- Lu, Lu, et al. "Learning Nonlinear Operators via DeepONet Based on the Universal Approximation Theorem of Operators." *Nature Machine Intelligence* (2021). ([Paper](https://arxiv.org/abs/1910.03193))
- Li, Zongyi, et al. "Fourier Neural Operator for Parametric Partial Differential Equations." *ICLR* (2021). ([Paper](https://arxiv.org/abs/2010.08895))
- Pathak, Jaideep, et al. "FourCastNet: A Global Data-driven High-resolution Weather Model using Adaptive Fourier Neural Operators." *arXiv preprint arXiv:2202.11214* (2022). ([Paper](https://arxiv.org/abs/2202.11214))
- Wen, Gege, et al. "U-FNO: An Enhanced Fourier Neural Operator-Based Deep-Learning Model for Multiphase Flow." *Advances in Water Resources* (2022). ([Paper](https://arxiv.org/abs/2109.03697))
- Yin, Minglang, et al. "Simulating Progressive Intramural Damage Leading to Aortic Dissection Using DeepONet: An Operator-Regression Neural Network." *Journal of the Royal Society Interface* (2022). ([Paper](https://arxiv.org/abs/2108.11985))
- Mao, Zhiping, et al. "DeepM&Mnet for Hypersonics: Predicting the Coupled Flow and Finite-Rate Chemistry Behind a Normal Shock Using Neural-Network Approximation of Operators." *Physics of Fluids* (2021). ([Paper](https://arxiv.org/abs/2011.03349))
