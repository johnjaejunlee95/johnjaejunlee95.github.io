---
layout: distill
title: "[Conceptual Background] Sharpness-Aware Minimization Through the Lens of Shrinkage Theory"
date: 2026-10-19 00:00:00 +0000
description: >
  In this post, I revisit Sharpness-Aware Minimization (SAM) through Hessian curvature and explore how its geometry connects to shrinkage theory and covariance eigenvalues.
authors:
  - name: Jae-Jun Lee
    affiliations:
      name: UNIST
bibliography: blogs.bib
comments: true
hidden: false
tags: [Sharpness-Aware Minimization, Shrinkage Theory, Loss Landscape, Hessian, Optimization]
mathjax: true
_meta: >
  <meta name="twitter:card" content="summary">
  <meta name="twitter:title" content="[Conceptual Background] Sharpness-Aware Minimization Through the Lens of Shrinkage Theory">
  <meta name="twitter:description" content="Understanding SAM through Hessian curvature and the geometric intuition of spectral shrinkage.">
---

*<mark>(This post was translated from the original Korean version with the assistance of ChatGPT.)</mark>*


**TL;DR:** I revisit Sharpness-Aware Minimization (SAM) through Hessian curvature and trace a geometric analogy to classical Shrinkage Theory.

## About Generalization & Robustness in Deep Learning

**Generalization** and **robustness** sit near the top of almost every deep learning conversation, largely because real-world data are messy. Noise slips past preprocessing, sample sizes are limited, and even a clean training set offers no guarantee that deployment data will match the same quality or distribution.

Among the many methods proposed to cope with this gap, **Sharpness-Aware Minimization (SAM)** [[3]](#ref3) has stood out. Below, I first recap how SAM works and then look at it from a slightly different angle, linking loss-landscape geometry to classical Shrinkage Theory.

### Deep Learning Models Are Overparameterized

Before turning to SAM, consider what training a neural network actually does. A model maps inputs to predictions through $f(x;\theta)$ with trainable parameters $\theta\in\mathbb{R}^d$, and training searches for a point in $\mathbb{R}^d$ that fits the task well:

$$\hat{y}=f(x;\theta)$$

Modern networks are heavily overparameterized; even a modest architecture like ResNet-18 has roughly 11.7 million parameters. Because of that excess capacity, countless distinct parameter settings can achieve almost the same low training loss.

That brings us straight to **overfitting**. Fitting the training set tightly does not guarantee good predictions on unseen inputs. Modern studies of overparameterization show that the link between model size and generalization is subtler than classical theory assumed [[1]](#ref1)[[2]](#ref2), as seen in phenomena like *double descent*. Even so, the core practical worry remains: **a low training loss alone does not ensure reliable behavior when inputs shift**, because an expressive model can easily absorb dataset-specific noise.

*(This is the setting where overfitting and generalization limits usually show up.)*

### Improving Generalization and Robustness

In practice, we want a model whose predictions stay steady under small, realistic shifts in the input or environment. Two broad levers help push training in that direction:

1. **Expand data diversity**, either by collecting more data or applying data augmentation.
2. **Modify the training objective or optimizer** so it prefers solutions that are less sensitive to perturbations.

The first exposes the model to more variation; the second shapes the geometry of the solution itself. SAM works through the second lever, with one important caveat: **SAM perturbs the parameters, not the input data directly.** Its link to generalization and data robustness is a strong motivation backed by empirical gains, though not a universal guarantee.

With that distinction set, let us look at SAM through the loss landscape.


## What Is Sharpness-Aware Minimization (SAM)?

### Sharp Minima & Flat Minima

SAM approaches generalization through the **geometry of the loss landscape**. During training, we normally track only the scalar loss value, yet two solutions with identical training loss can sit in completely different local neighborhoods.

Figure 1 contrasts a **flat minimum** with a **sharp minimum**.

*(For more on visualizing neural-network loss landscapes, see [[4]](#ref4).)*

![Loss landscape: flat and sharp minima]({{ '/assets/img/26-10-17/losslandscape.png' | relative_url }}){: .post-image}

<center><b>Figure 1. Flat Minima vs. Sharp Minima</b></center>
&nbsp;

Around a **sharp minimum**, nudging the weights slightly sends the loss shooting upward. Around a **flat minimum**, the same perturbation barely moves the loss. Two models can match on training loss while having very different local sensitivity.

That observation motivates SAM: **instead of minimizing the loss only at a single point, search for a point whose entire surrounding neighborhood stays low.** Steering optimization toward flatter basins often improves generalization.

### Sharpness-Aware Minimization (SAM)

Standard gradient descent computes the loss at the current weights $\theta$ and steps downhill. **SAM adds a look-ahead step: it first finds a nearby perturbation that spikes the loss, then updates the weights to bring that worst-case loss down.** Training accounts for both the current loss and how sharply the loss rises nearby.

Formally, SAM solves a min-max objective:

$$\min_{\theta}\max_{\|\epsilon\|_2\leq\rho}\mathcal{L}(\theta+\epsilon)$$

Here, $\theta$ represents the model weights, $\mathcal{L}$ is the loss, $\epsilon$ is a parameter perturbation, and $\rho$ sets the maximum perturbation radius. The objective splits naturally into two stages:

- **<span style="color: red;">Inner Maximization</span>**: Find the perturbation $\epsilon$ inside the $\rho$-ball that maximizes the loss around $\theta$.
- **<span style="color: blue;">Outer Minimization</span>**: Update $\theta$ to lower the loss at that perturbed point.

Intuitively, SAM repeatedly probes for the steepest uphill direction and pushes it down, flattening sharp valleys rather than just sliding into the deepest narrow trench. Here is how both steps are computed in practice.

#### Inner Maximization

Exact **Inner Maximization** over a ball of radius $\rho$ is intractable in deep learning: with millions of parameters, searching every direction is out of the question.

The standard engineering escape hatch is local **approximation** via a **Taylor expansion**. Expanding to second order gives:

$$\mathcal{L}(\theta+\epsilon)\approx\mathcal{L}(\theta)+\underbrace{\nabla_{\theta}\mathcal{L}(\theta)^\top\epsilon}_{\text{First-order}}+\underbrace{\frac{1}{2}\epsilon^\top H(\theta)\epsilon}_{\text{Second-order}}$$

Here, $H(\theta)=\nabla_{\theta}^{2}\mathcal{L}(\theta)$ is the **Hessian matrix**, which captures local curvature. The first-order term tracks the slope along $\epsilon$, while the second-order term captures how fast that slope bends.

Solving the inner maximization with the Hessian included is costly; even though Hessian-vector products avoid materializing the full matrix, extra passes quickly add up. For speed, practical SAM drops the second-order term and uses a **first-order approximation**:

$$\mathcal{L}(\theta+\epsilon)\approx\mathcal{L}(\theta)+\nabla_{\theta}\mathcal{L}(\theta)^\top\epsilon$$

*(The original SAM paper also explores higher-order variants, but the first-order version strikes the cleanest balance between speed and accuracy.)*

Now we need the **worst-case perturbation** inside the $\rho$-ball. Replacing the exact inner problem

$$\epsilon^{\ast}=\arg\max_{\|\epsilon\|_2\leq\rho}\mathcal{L}(\theta+\epsilon)$$

with the first-order surrogate gives:

$$\hat{\epsilon}=\arg\max_{\|\epsilon\|_2\leq\rho}\nabla_{\theta}\mathcal{L}(\theta)^\top\epsilon$$

Because $\mathcal{L}(\theta)$ does not depend on $\epsilon$, it drops out, leaving us to maximize the inner product between the gradient and $\epsilon$.

By the **Cauchy-Schwarz inequality**:

$$\nabla_{\theta}\mathcal{L}(\theta)^\top\epsilon\leq\|\nabla_{\theta}\mathcal{L}(\theta)\|_2\|\epsilon\|_2\leq\rho\|\nabla_{\theta}\mathcal{L}(\theta)\|_2$$

Whenever the gradient is nonzero, equality holds by aligning $\epsilon$ directly with the gradient at full radius $\rho$:

$$\boxed{\hat{\epsilon}=\rho\frac{\nabla_{\theta}\mathcal{L}(\theta)}{\|\nabla_{\theta}\mathcal{L}(\theta)\|_2}}$$

We simply normalize the gradient and scale it to length $\rho$. With a single extra gradient call, **SAM estimates the worst-case neighbor** instead of searching parameter space exhaustively. Of course, $\hat{\epsilon}$ maximizes the *linearized* loss rather than the exact nonlinear loss, trading some precision for practicality.

#### Outer Minimization

Once we have $\hat{\epsilon}$, **Outer Minimization** lowers the loss at the perturbed weights $\theta + \hat{\epsilon}$.

The only structural change from standard SGD is *where* we evaluate the gradient. Rather than taking the gradient at $\theta$, SAM shifts to $\theta+\hat{\epsilon}$ and differentiates the surrogate loss:

$$\mathcal{L}_{\mathrm{SAM}}(\theta)\approx\mathcal{L}(\theta+\hat{\epsilon}(\theta))$$

One subtlety appears right away: $\hat{\epsilon}(\theta)$ itself depends on $\nabla_\theta \mathcal{L}(\theta)$, so differentiating through it by the chain rule introduces second-order terms.

In practice, SAM **treats $\hat{\epsilon}$ as constant during the outer gradient computation**, dropping those higher-order terms. Under regularity conditions with an *exact* inner maximizer, the envelope theorem justifies skipping the derivative through the maximizer; with SAM's approximate $\hat{\epsilon}$, the resulting outer gradient is an approximation too:

$$\boxed{\nabla_{\theta}\mathcal{L}_{\mathrm{SAM}}(\theta)\approx\nabla_{\phi}\mathcal{L}(\phi)\big|_{\phi=\theta+\hat{\epsilon}(\theta)}}$$

That avoids any Hessian computation in the outer loop. With learning rate $\eta$, the update becomes:

$$\boxed{\theta_{t+1}=\theta_t-\eta\nabla_{\phi}\mathcal{L}(\phi)\big|_{\phi=\theta_t+\hat{\epsilon}_t}}$$

Notice the asymmetry: **the gradient is evaluated at the perturbed point $\theta_t+\hat{\epsilon}_t$, then applied back at the original point $\theta_t$.** SAM peeks uphill, grabs the slope there, and uses it to steer the current weights.

The main trade-off is runtime: **computing one gradient for the ascent step and a second for the descent step roughly doubles the gradient cost per iteration** compared with standard SGD.

### Recap of SAM

Summarizing SAM in one place:

- **Objective**: Prefer solutions with low worst-case loss in a $\rho$-neighborhood, promoting flatter minima and stronger generalization.
- **Update loop**:
  1. **Ascent perturbation**: Compute the gradient at $\theta_t$ and step to the approximate worst-case neighbor.

     $$\hat{\epsilon}_t=\rho\frac{\nabla_{\theta}\mathcal{L}(\theta_t)}{\|\nabla_{\theta}\mathcal{L}(\theta_t)\|_2}$$

  2. **Perturbed gradient**: Evaluate the gradient at $\phi=\theta_t+\hat{\epsilon}_t$.

     $$\nabla_{\phi}\mathcal{L}(\phi)\big|_{\phi=\theta_t+\hat{\epsilon}_t}$$

  3. **Parameter update**: Update $\theta_t$ using the perturbed gradient.

     $$\theta_{t+1}=\theta_t-\eta\nabla_{\phi}\mathcal{L}(\phi)\big|_{\phi=\theta_t+\hat{\epsilon}_t}$$

- **Intuition**: Find the nearby direction where loss climbs fastest, then push that peak down.
- **Cost**: Two backprop passes per step, roughly $2\times$ the gradient cost of SGD.

A wave of follow-up work has tried to improve SAM's sharpness measure or cut its overhead. Notable variants include:

- **Adaptive SAM (ASAM)** [[5]](#ref5): Rescales the perturbation ball with parameter magnitudes so sharpness stays invariant to weight rescaling.
- **Surrogate Gap SAM (GSAM)** [[6]](#ref6): Explicitly minimizes the surrogate gap alongside the perturbed loss to push for even flatter minima.
- **Efficient SAM (ESAM)** [[7]](#ref7): Trims compute cost by perturbing subsets of weights and selecting the most informative training samples.
- **Bayesian SAM (BayesianSAM)** [[8]](#ref8): Recasts SAM in a Bayesian framework, giving sharpness-aware training a probabilistic footing.
- **LookSAM** [[9]](#ref9): Reuses components of previous SAM updates across steps to avoid running the full two-pass update every iteration.

More recently, interest has moved beyond improving SAM on supervised benchmarks to asking **what flatness means in other paradigms**. For instance, work from our lab has studied flatness in Reinforcement Learning [[10]](#ref10) and Generative Models [[11]](#ref11), and similar questions keep surfacing across machine learning.


## Linking SAM to Shrinkage Theory

While working on SAM, I got to discuss it with a leading researcher in the field. Looking at the update, they remarked casually: *"This looks quite similar to shrinkage methods."* The connection did not click for me right away. After mulling it over and bouncing ideas back and forth (including a few conversations with an LLM), a neat geometric parallel started to take shape.

The analogy alone may not be enough for a standalone paper, yet it is clean enough to be worth writing down. **My aim here is not to claim SAM and Shrinkage Theory are mathematically identical, but to highlight how both look remarkably similar through the lens of a matrix eigen-spectrum.**

*(After all, Muon began as a blog post before turning into a serious research thread. Maybe this analogy sparks something useful down the road too!)*

### SAM from a Hessian Perspective

Up to now, we treated SAM purely as an algorithm. Stepping back, its behavior connects directly to **convexity**, **loss curvature**, and the **Hessian**.

Practical SAM skips computing the Hessian explicitly, yet because it penalizes local loss sensitivity, **the Hessian is still the cleanest tool for describing the geometry of solutions SAM prefers.**

*(Related methods like FisherSAM shape perturbations using the Fisher Information Matrix (FIM), which relates to the Hessian without being identical to it in general.)*

Return to the second-order Taylor expansion:

$$\mathcal{L}(\theta+\epsilon)\approx\mathcal{L}(\theta)+\nabla_{\theta}\mathcal{L}(\theta)^\top\epsilon+\frac{1}{2}\epsilon^\top H(\theta)\epsilon$$

At a differentiable local minimum $\theta^{\ast}$, the gradient vanishes ($\nabla_{\theta}\mathcal{L}(\theta^{\ast})=0$), wiping out the first-order term:

$$\mathcal{L}(\theta^{\ast}+\epsilon)\approx\mathcal{L}(\theta^{\ast})+\frac{1}{2}\epsilon^\top H(\theta^{\ast})\epsilon$$

Near a minimum, **second-order loss growth is governed entirely by the Hessian**, which brings its eigenvalues into focus.

Because the Hessian of a twice continuously differentiable scalar loss is symmetric, it admits an eigendecomposition:

$$H(\theta^{\ast})=Q\Lambda Q^\top,\qquad\Lambda=\operatorname{diag}(\lambda_1,\ldots,\lambda_d)$$

**Each eigenvector in $Q$ picks out a direction in parameter space, and its eigenvalue $\lambda_i$ measures the curvature along that direction.** Near a minimum, these nonnegative eigenvalues tell us how fast the loss rises in every direction.

Large eigenvalues mark steep, high-curvature directions; small eigenvalues mark flat ones. A 2D picture makes this immediate. With eigenvalues $\lambda_1=10$ and $\lambda_2=1$, moving along the first direction spikes the loss far faster than moving along the second, stretching the level sets into narrow **ellipses**. When $\lambda_1=\lambda_2=1$, curvature is identical in all directions and the contours become **isotropic** circles.

<div class="post-image-pair" style="--post-image-width: 290px;">
  <img src="{{ '/assets/img/26-10-17/anisotropic.png' | relative_url }}" alt="Anisotropic Hessian contour">
  <img src="{{ '/assets/img/26-10-17/isotropic.png' | relative_url }}" alt="Isotropic Hessian contour">
</div>

<center><b>Figure 2. Comparison of Anisotropic and Isotropic Hessian Contours</b></center>
<br>

Notice that **flatness and isotropy are distinct properties**. Flatness is about keeping curvature *small*; isotropy is about keeping curvature *even across directions*. Scaling every eigenvalue down by the same constant flattens the basin without making its ellipses any rounder.

Now plug this second-order expansion into SAM's inner maximization at $\theta^{\ast}$:

$$\mathcal{L}_{\mathrm{SAM}}(\theta^{\ast})\approx\mathcal{L}(\theta^{\ast})+\max_{\|\epsilon\|_2\leq\rho}\frac{1}{2}\epsilon^\top H(\theta^{\ast})\epsilon$$

Because the Hessian's eigenvectors form an orthonormal basis, we can expand any perturbation $\epsilon$ in that basis:

$$\epsilon=\sum_{i=1}^{d}a_iq_i$$

where $a_i$ is the perturbation component along eigenvector $q_i$. Substituting into the quadratic form yields:

$$\epsilon^\top H(\theta^{\ast})\epsilon=\sum_{i=1}^{d}\lambda_i a_i^2$$

Under SAM's norm constraint $\|\epsilon\|_2^2=\sum_{i=1}^{d}a_i^2\leq\rho^2$, allocating all of the perturbation budget to the steepest eigenvector maximizes the quadratic loss increase:

$$\epsilon^\top H(\theta^{\ast})\epsilon=\sum_{i=1}^{d}\lambda_i a_i^2\leq\lambda_{\max}(H(\theta^{\ast}))\sum_{i=1}^{d}a_i^2\leq\rho^2\lambda_{\max}(H(\theta^{\ast}))$$

Since the Hessian at a twice-differentiable local minimum is Positive Semi-Definite (PSD), this bound is attained by a perturbation of length $\rho$ along a top eigenvector (when $\lambda_{\max} > 0$), giving the classic local quadratic view of SAM:

$$\boxed{\mathcal{L}_{\mathrm{SAM}}(\theta^{\ast})\approx\mathcal{L}(\theta^{\ast})+\frac{\rho^2}{2}\lambda_{\max}(H(\theta^{\ast}))}$$

Near a local minimum, **SAM's worst-case neighborhood penalty scales directly with the maximum Hessian eigenvalue $\lambda_{\max}(H)$**. Between two solutions with similar training loss, SAM favors the one with lower dominant curvature. (Keep in mind that this is a local second-order view of the *objective*, not a claim that first-order SAM computes or monotonically shrinks $\lambda_{\max}$ on every step.)

Geometrically, damping an overly large dominant eigenvalue also tends to make stretched, anisotropic contours less extreme. In statistics, pulling extreme eigenvalues toward a common center has a well-known name: **Shrinkage Theory**.

### What Is Shrinkage Theory?

#### Shrinkage Theory

In statistics, **Shrinkage Theory** is the practice of **pulling a raw data estimate toward a reference target to get better overall accuracy**.

Real datasets are finite and noisy, so even a sound estimator can bounce around the true parameter. Rather than trusting the raw sample estimate blindly, a shrinkage estimator blends it with a **shrinkage target** $\theta_0$:

$$\hat{\theta}_{\mathrm{shrink}}=(1-\alpha)\hat{\theta}+\alpha\theta_0$$

Here, $\hat{\theta}$ is the empirical estimate, $\theta_0$ is a reference value (drawn from prior knowledge, a grand mean, or another stable anchor), and $\alpha\in[0,1]$ controls how strongly we pull toward it. Setting $\alpha=0$ keeps the raw estimate; setting $\alpha=1$ uses only the target; values in between interpolate smoothly.

Pulling an unbiased estimate *away* from the data sounds backwards at first. The payoff comes from the **Bias-Variance Tradeoff** [[12]](#ref12). For a scalar estimator, Mean Squared Error (MSE) splits cleanly into squared bias plus variance:

$$\mathrm{MSE}(\hat{\theta})=\mathrm{Bias}(\hat{\theta})^2+\mathrm{Var}(\hat{\theta})$$

**Bias** tracks whether the estimator is centered on the true value on average; **Variance** tracks how wildly it jumps across different samples. A great estimator balances both.

Figure 3 shows the classic Bias-Variance Tradeoff.

![Bias-variance tradeoff]({{ '/assets/img/26-10-17/bias_variance_tradeoff.png' | relative_url }}){: .post-image style="--post-image-width: 640px;"}

<center><b>Figure 3. Bias-Variance Tradeoff</b></center>

<br>

A quick scalar calculation shows how shrinkage wins. Suppose $\hat{\theta}$ is an unbiased estimator of $\theta$:

$$\mathbb{E}[\hat{\theta}]=\theta$$

Applying shrinkage with fixed $\alpha$ and fixed target $\theta_0$ gives:

$$\hat{\theta}_{\mathrm{shrink}}=(1-\alpha)\hat{\theta}+\alpha\theta_0$$

Taking expectations:

$$\mathbb{E}[\hat{\theta}_{\mathrm{shrink}}]=(1-\alpha)\theta+\alpha\theta_0$$

So shrinkage introduces a bias proportional to how far the target sits from the truth:

$$\mathrm{Bias}(\hat{\theta}_{\mathrm{shrink}})=\mathbb{E}[\hat{\theta}_{\mathrm{shrink}}]-\theta=\alpha(\theta_0-\theta)$$

At the same time, it scales variance down quadratically:

$$\mathrm{Var}(\hat{\theta}_{\mathrm{shrink}})=(1-\alpha)^2\mathrm{Var}(\hat{\theta})$$

Because $\alpha\in[0,1]$ implies $(1-\alpha)^2\leq1$, **variance drops whenever $\alpha > 0$**. Putting both pieces into the MSE formula yields:

$$\boxed{\mathrm{MSE}(\hat{\theta}_{\mathrm{shrink}})=\alpha^2(\theta_0-\theta)^2+(1-\alpha)^2\mathrm{Var}(\hat{\theta})}$$

Whenever the variance savings outweigh the added squared bias, total error falls.

Take a concrete example: let $\theta=3$, suppose $\hat{\theta}$ is unbiased with variance $4$, and pick $\theta_0=2$ and $\alpha=0.5$. Comparing MSE before and after shrinkage:

$$\mathrm{MSE}(\hat{\theta})=0+4=4$$

$$\mathrm{MSE}(\hat{\theta}_{\mathrm{shrink}})=(0.5)^2(2-3)^2+(1-0.5)^2(4)=1.25$$

Accepting a bit of bias slashes total error by more than two-thirds. Of course, shrinkage is no free lunch: a bad target or an overly aggressive $\alpha$ will make MSE worse. Still, classical results like the **James-Stein estimator** [[13]](#ref13) show that in higher dimensions, shrinking a multivariate Gaussian mean estimator can strictly improve squared-error risk under mild conditions.

Now let us tie this back to our Hessian analysis of SAM. Scalar shrinkage acts on single numbers, whereas we care about *matrix eigenvalues*. That leads directly to **Covariance Shrinkage**.

#### Covariance Shrinkage

**Covariance Shrinkage** brings the exact same idea to covariance matrices. Like a Hessian, a covariance matrix is symmetric, and its eigenvectors and eigenvalues describe how data spread along orthogonal directions.

In high dimensions, estimating the true covariance from limited samples produces a noisy **Sample Covariance Matrix** $S$: extreme sample eigenvalues get overstated, tiny ones get underestimated, and $S$ can easily turn ill-conditioned or singular.

To stabilize it, Ledoit and Wolf [[14]](#ref14) shrink $S$ toward a scaled identity target:

$$\hat{\Sigma}_{\mathrm{shrink}}=(1-\alpha)S+\alpha\mu I$$

where $I$ is the identity matrix and $\mu$ sets the target scale, commonly the average eigenvalue $\mu=\mathrm{tr}(S)/d$.

Structurally, this mirrors our scalar shrinkage formula, only now applied to an entire matrix. The really neat part is what it does **directly to the eigenvalues**.

Writing the eigendecomposition $S=Q\Lambda Q^\top$ and noting that the isotropic target shares the same orthogonal basis ($\mu I = Q(\mu I)Q^\top$ since $Q^\top Q = I$), we get:

$$\hat{\Sigma}_{\mathrm{shrink}}=Q\left((1-\alpha)\Lambda+\alpha\mu I\right)Q^\top$$

Because $S$ and $\mu I$ commute in the same eigenbasis, **isotropic shrinkage leaves all eigenvectors untouched and transforms only the eigenvalues**:

$$\boxed{\hat{\lambda}_i=(1-\alpha)\lambda_i+\alpha\mu}$$

Every eigenvalue moves toward the mean $\mu$: big eigenvalues get pulled down, small ones get nudged up. As a result, the gaps between eigenvalues contract uniformly by $(1-\alpha)$:

$$\hat{\lambda}_i-\hat{\lambda}_j=(1-\alpha)(\lambda_i-\lambda_j)$$

Visually, going back to Figure 2, contracting the eigenvalue spread rounds out an elongated ellipse into a more isotropic shape.

Look specifically at what happens to the **maximum eigenvalue** $\lambda_{\max}$. Since $\mu$ is the mean eigenvalue, $\lambda_{\max}\geq\mu$, and its excess above the mean shrinks directly by $(1-\alpha)$:

$$\hat{\lambda}_{\max}-\mu=(1-\alpha)(\lambda_{\max}-\mu)$$

That **spectral contraction**, pulling the largest eigenvalue down toward the bulk, is what immediately echoed SAM's Hessian picture for me.

To be clear, Covariance Shrinkage exists to stabilize noisy covariance estimates, not to flatten a neural network's loss landscape. Covariance Shrinkage directly modifies a matrix's spectrum, whereas SAM minimizes a worst-case neighborhood loss and indirectly favors points with smaller dominant Hessian curvature $\lambda_{\max}(H)$.

Saying "SAM and Shrinkage are the same algorithm" would overreach: SAM neither shrinks every Hessian eigenvalue toward its mean nor guarantees an isotropic minimum. Yet both share a recognizable geometric instinct: **reining in extreme spectral directions**.


## Conclusion

### Wrap-Up

*(Almost done!)*

Let us bring both sides together in one clean equation. Near a twice-differentiable local minimum, SAM's worst-case quadratic loss increase depends on the top Hessian eigenvalue:

$$\mathcal{S}_{\rho}(H):=\max_{\|\epsilon\|_2\leq\rho}\frac{1}{2}\epsilon^\top H\epsilon=\frac{\rho^2}{2}\lambda_{\max}(H)$$

Now suppose we **hypothetically apply the isotropic shrinkage map from Covariance Shrinkage to the Hessian $H$**:

$$\tilde{H}=(1-\alpha)H+\alpha\mu I,\qquad\mu=\frac{\mathrm{tr}(H)}{d}$$

Because this map pulls $\lambda_{\max}(H)$ toward the mean eigenvalue $\mu$, the excess worst-case quadratic sharpness contracts by the exact same factor $(1-\alpha)$:

$$\boxed{\mathcal{S}_{\rho}(\tilde{H})-\frac{\rho^2}{2}\mu=(1-\alpha)\left(\mathcal{S}_{\rho}(H)-\frac{\rho^2}{2}\mu\right)}$$

Again, *this boxed identity is not a description of SAM's actual optimization trajectory*; it simply shows what happens if you apply isotropic spectral shrinkage to a Hessian. SAM does not contract the entire Hessian spectrum or enforce isotropy.

Even so, the equation captures the heart of the analogy: **both SAM and Covariance Shrinkage push back against disproportionately large spectral directions.** Viewed carefully, SAM behaves a bit like an *implicit shrinkage pressure on dominant curvature*, bridging two ideas that started in completely different corners of statistics and optimization.

### Final Remarks

It has been a while since I wrote a long conceptual post, and this one grew longer than I expected as I tried to keep both the geometric intuition and the math intact. I plan to keep refining it as I revisit these ideas and the surrounding literature. If you catch any mistakes or have another angle on this connection, I would love to hear your thoughts. 😀😀

*Thanks for sticking with such a long post!*

---

## References

<a id="ref1">[1]</a> Zhang, Chiyuan, et al. "Understanding Deep Learning Requires Rethinking Generalization." ICLR (2017). ([Paper](https://arxiv.org/abs/1611.03530))

<a id="ref2">[2]</a> Nakkiran, Preetum, et al. "Deep Double Descent: Where Bigger Models and More Data Hurt." ICLR (2020). ([Paper](https://openreview.net/pdf?id=B1g5sA4twr))

<a id="ref3">[3]</a> Foret, Pierre, et al. "Sharpness-Aware Minimization for Efficiently Improving Generalization." ICLR (2021). ([Paper](https://arxiv.org/abs/2010.01412))

<a id="ref4">[4]</a> Li, Hao, et al. "Visualizing the Loss Landscape of Neural Nets." NeurIPS (2018). ([Paper](https://arxiv.org/abs/1712.09913))

<a id="ref5">[5]</a> Kwon, Jungmin, et al. "ASAM: Adaptive Sharpness-Aware Minimization for Scale-Invariant Learning of Deep Neural Networks." ICML (2021). ([Paper](https://arxiv.org/abs/2102.11600))

<a id="ref6">[6]</a> Zhuang, Juntang, et al. "Surrogate Gap Minimization Improves Sharpness-Aware Training." ICLR (2022). ([Paper](https://arxiv.org/abs/2203.08065))

<a id="ref7">[7]</a> Du, Jiawei, et al. "Efficient Sharpness-Aware Minimization for Improved Training of Neural Networks." ICLR (2022). ([Paper](https://arxiv.org/abs/2110.03141))

<a id="ref8">[8]</a> Möllenhoff, Thomas, and Mohammad Emtiyaz Khan. "SAM as an Optimal Relaxation of Bayes." ICLR (2023). ([Paper](https://arxiv.org/abs/2210.01620))

<a id="ref9">[9]</a> Liu, Yong, et al. "Towards Efficient and Scalable Sharpness-Aware Minimization." CVPR (2022). ([Paper](https://arxiv.org/abs/2203.02714))

<a id="ref10">[10]</a> Lee, Hyun Kyu, and Sung Whan Yoon. "Flat Reward in Policy Parameter Space Implies Robust Reinforcement Learning." ICLR (2025). ([Paper](https://openreview.net/forum?id=4OaO3GjP7k))

<a id="ref11">[11]</a> Lee, Taehwan, et al. "Understanding Flatness in Generative Models: Its Role and Benefits." ICCV (2025). ([Paper](https://arxiv.org/abs/2503.11078))

<a id="ref12">[12]</a> Geman, Stuart, Elie Bienenstock, and René Doursat. "Neural Networks and the Bias/Variance Dilemma." *Neural Computation* 4(1) (1992). ([Paper](https://ieeexplore.ieee.org/document/6797087/))

<a id="ref13">[13]</a> James, William, and Charles Stein. "Estimation with Quadratic Loss." *Proceedings of the Fourth Berkeley Symposium on Mathematical Statistics and Probability* (1961). ([Source link from original post](https://link.springer.com/chapter/10.1007/978-1-4612-0919-5_30))

<a id="ref14">[14]</a> Ledoit, Olivier, and Michael Wolf. "A Well-Conditioned Estimator for Large-Dimensional Covariance Matrices." *Journal of Multivariate Analysis* (2004). ([Paper](https://www.sciencedirect.com/science/article/pii/S0047259X03000964))
