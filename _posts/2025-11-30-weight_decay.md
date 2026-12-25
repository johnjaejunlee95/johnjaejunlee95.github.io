---
layout: distill
title: "[Conceptual Background] Rethinking on Weight Decay"
date: 2025-11-30 00:00:00 +0000
description: >
  In this post, I take a closer look at Weight Decay (WD), a staple of modern deep learning. Most explanations stop at its effect on overfitting, so here I examine two deeper perspectives: how WD acts as a Gaussian prior in statistical estimation, and why large language models still rely on strong WD even when overfitting is barely a concern.
authors:
  - name: Jae-Jun Lee
    affiliations:
      name: UNIST
bibliography: blogs.bib
comments: true
hidden: false
tags: [Weight Decay, Gaussian Prior, LLM, LR Decay]
mathjax: true
_meta: >
  <meta name="twitter:card" content="summary">
  <meta name="twitter:title" content="[Conceptual Background] Rethinking on Weight Decay">
  <meta name="twitter:description" content="In this post, I take a closer look at Weight Decay (WD), a staple of modern deep learning. Most explanations stop at its effect on overfitting, so here I examine two deeper perspectives: how WD acts as a Gaussian prior in statistical estimation, and why large language models still rely on strong WD even when overfitting is barely a concern.">
---

## Recap of Weight Decay (WD)

Weight Decay (WD) is used almost everywhere in modern deep learning, most famously to **prevent overfitting**. Before looking deeper, let us quickly recall how it is usually introduced:


$$
\begin{equation} 

\mathcal{L}_{total}= \textcolor{red}{\underbrace{\frac{1}{n}\sum_{i=0}^n \ell(f(x_i;\theta), y_i)}_{\text{Loss Function }(\mathcal{L}(\theta))}} + \textcolor{blue}{\underbrace{\frac{\lambda}{2}||\theta||_2}_{\text{WD}}} \label{eq:weight_decay} 

\end{equation}
$$


Alongside minimizing the task loss, WD adds a penalty that **shrinks the norm of the model's weights**. Pushing weights closer to zero limits model complexity, which in turn helps keep overfitting in check.

Yet stopping at "WD prevents overfitting" misses half the picture. Consider modern large language models (LLMs): they train for roughly a single epoch over massive datasets, so classic overfitting is barely an issue. Even so, LLM recipes routinely apply an even **stronger WD coefficient $\lambda$**.

In this post, I want to unpack what WD is actually doing through two lenses: a statistical view and an optimization view.



## 1) WD Is Really a Prior Distribution

One standard assumption shows up constantly in statistical modeling for deep learning: when we need a prior distribution, we reach for a **Gaussian distribution**. It is mathematically clean and completely determined by just its mean and variance. Let us start from that same assumption here:

> **Assumption:** The model weights follow a **Gaussian distribution**.

Under this assumption, weight decay takes on a precise probabilistic meaning:

> **WD is equivalent to Maximum A Posteriori (MAP) estimation with a Gaussian prior over the weights.**

To see why, let us step away from optimization for a moment and view deep learning training from a **probabilistic estimation perspective**.

*(This section synthesizes Chapter 3.3 of Bishop's PRML along with several related references.)*



### From MLE to MAP



In standard training, we search for the parameters $\theta$ that minimize a loss function such as MSE or cross-entropy. Statistically, this corresponds to **Maximum Likelihood Estimation (MLE)**: choosing $\theta$ to maximize the probability $p(\mathcal{D} \mid \theta)$ of observing our dataset $\mathcal{D}$:


$$
\begin{equation} 
\theta_{\text{MLE}} = \arg\max_{\theta} p(\mathcal{D} \mid \theta) \end{equation}
$$


Flipping the sign turns this maximization into minimizing the negative log-likelihood, which gives the loss function $\mathcal{L}(\theta)$ we normally optimize.

Although MLE is universal, it has a built-in blind spot: **it trusts the observed dataset $\mathcal{D}$ completely**. Parameters $\theta^\ast$ that are optimal for one dataset $\mathcal{D}_1$ may generalize poorly to a slightly shifted dataset $\mathcal{D}_2$. When $\mathcal{D}$ is small or skewed, MLE happily memorizes its quirks and noise, which is the root of overfitting.

One natural remedy is to introduce a **prior assumption about $\theta$ before looking at $\mathcal{D}$**. From a Bayesian perspective, instead of maximizing the likelihood alone, we maximize the posterior distribution over $\theta$ given the data. This is **Maximum A Posteriori (MAP)** estimation:


$$
\begin{equation} 
\theta_{\text{MAP}} = \arg\max_\theta p(\theta \mid \mathcal{D}) 
\end{equation}
$$


Applying Bayes' theorem expands $p(\theta \mid \mathcal{D})$ to:


$$
\begin{equation} 
\theta_{\text{MAP}} = \arg\max_\theta \frac{p(\mathcal{D} \mid \theta) p (\theta)}{p(\mathcal{D})} 
\end{equation}
$$


Because $p(\mathcal{D})$ does not depend on $\theta$, finding $\theta_{\text{MAP}}$ reduces to maximizing the product of the **likelihood** $p(\mathcal{D} \mid \theta)$ and the **prior** $p(\theta)$. Now we just need to specify $p(\theta)$.



### Prior Knowledge: A Gaussian Prior on $\mathbf{\theta}$



Suppose the weights follow an isotropic zero-mean Gaussian prior $\mathcal{N}(0, \sigma^2 I)$:


$$
\begin{equation} 
\theta \sim \mathcal{N}(0, \sigma^2I) \;\; \Rightarrow \;\;  p(\theta) \propto \exp(-\frac{\|\theta\|_2}{2\sigma^2}) \label{eq:prior_gaussian} 
\end{equation}
$$


Plugging this prior into the MAP objective, taking logarithms to turn the product into a sum, and negating to form a minimization problem yields:


$$
\begin{aligned} 
\theta_{MAP} &= \arg\min_\theta \left[ -\log p(\mathcal{D}|\theta) - \log p(\theta) \right] \\ &= \arg\min_\theta \left[ \underbrace{\mathcal{L}(\theta)}_{=\text{MLE}} - \log \left( \exp\left( -\frac{||\theta||^2}{2\sigma^2} \right) \right) \right] 
\end{aligned}
$$


Simplifying the $\log$ and $\exp$ leaves:


$$
\begin{equation} 
\mathcal{L}= \textcolor{red}{\underbrace{\mathcal{L}(\theta)}_{=\text{MLE}}} + \textcolor{blue}{\underbrace{\frac{1}{2\sigma^2} ||\theta||^2}_{\text{Prior}}} \label{eq:map_min} 
\end{equation}
$$


Compare this directly with the weight decay objective in Eq.\eqref{eq:weight_decay}. Only the scalar coefficient differs: $\frac{\lambda}{2}$ in Eq.\eqref{eq:weight_decay} versus $\frac{1}{2\sigma^2}$ in Eq.\eqref{eq:map_min}. Setting **$\lambda = \frac{1}{\sigma^2}$ makes the two formulations identical.**



### What the WD Coefficient $\lambda$ Means

Seen this way, weight decay is not just an ad-hoc trick; it encodes a **Gaussian prior $\mathcal{N}(0, \sigma^2 I)$** on the weights (Eq. $\eqref{eq:prior_gaussian}$), where **$\lambda$ is inversely proportional to the prior variance $\sigma^2$**.

That inverse relationship explains what happens when $\lambda$ is tuned to either extreme:

- **Large $\lambda$ ($\sigma^2 \downarrow$):** A tight prior concentrates the weights sharply around zero. If the true solution requires larger weights to fit a broad dataset $\mathcal{D}$, training struggles to converge well.
- **Small $\lambda$ ($\sigma^2 \uparrow$):** A wide prior spreads probability mass loosely across parameter space. That behaves almost like having no prior at all, leaving the door open to overfitting.

This prior perspective also explains why modern architectures like **Vision Transformers (ViTs)** rely on much heavier WD than CNNs, even on standard datasets like ImageNet. Unlike CNNs, ViTs carry very little built-in inductive bias (such as pixel connectivity or spatial locality), which gives them far more degrees of freedom and a **much wider hypothesis space**.

That flexibility shines when data is practically unlimited, but with finite datasets it makes the model eager to memorize noise. Applying stronger WD tightens the prior, shrinks the effective search space, and keeps overfitting under control.

In short, rather than thinking of WD solely as a heuristic regularizer, it helps to see it as a **balance between data-driven fitting (MLE) and our prior belief about reasonable weights (a Gaussian prior)**.


## 2) WD in LLMs

So far, everything still ties back to overfitting. Yet as noted at the start, large language models apply strong WD even when overfitting is not really a concern. To understand why, let us switch back from statistics to an optimization perspective.

*(This section draws on Lecture 3 of Stanford's CS336: Language Modeling from Scratch.)*



### LLMs Only See Data Once

Unlike narrow task-specific models, LLMs such as GPT-3 and LLaMA are trained to be generalists, learning from enormous corpora scraped across the web. Because the dataset is so huge, **LLMs typically train for roughly a single epoch**, seeing each token once rather than cycling over the same examples repeatedly.

In that single-pass regime, **classic overfitting is barely an issue**. So why do LLM training runs still benefit from strong WD?



### Keeping Gradients Alive Under LR Decay

The answer comes from how WD interacts with **learning rate (LR) scheduling**. Most LLM runs use a schedule like **cosine decay**: warm up the learning rate early on, then decay it smoothly down toward zero near the end of training.

The subtle effect shows up **late in training**. As the learning rate shrinks, not only does each parameter step get smaller, but the effective drive from the gradient can weaken to the point where learning stalls.

Recent [empirical work](https://arxiv.org/pdf/2310.04415) highlights an intriguing phenomenon here, illustrated in <a href='#figure1'>Figure 1</a>. Even though stronger WD starts out with a slightly higher training loss early on, **it ends up converging to a noticeably lower training loss by the end of cosine decay**.

<center>
  <div class="post-image-pair">
    <img src="{{ '/assets/img/25-11-30/wd_lr_decay.png' | relative_url }}" alt="Training loss with cosine learning-rate decay">
    <img src="{{ '/assets/img/25-11-30/wd_lr_decay_v2.png' | relative_url }}" alt="Weight decay comparison with cosine learning-rate decay">
  </div>
  <figcaption>
    <a id='figure1'>Figure 1. Comparison of WD settings on cosine LR decay</a>
  </figcaption>
  <br>
</center>

In CS336, Professor Hashimoto interprets this effect as follows:

> **`(Paraphrased)`** As LR scheduling decays the learning rate late in training, updates shrink and learning can stall. **Applying stronger WD helps keep gradient magnitudes healthy near the end of training, allowing optimization to keep making progress.**

<a href='#figure2'>Figure 2</a> reinforces this interpretation from two angles.

On the **left**, comparing training and validation loss across different WD values shows that both curves sit virtually on top of each other whether WD is small or large. Because the **generalization gap stays near zero regardless of WD**, WD is clearly not acting as an overfitting guard in this setting.

On the **right**, switching to a **constant learning rate** (no decay) reverses the story from <a href='#figure1'>Figure 1</a>: stronger WD actually *increases* the training loss. Without LR decay, cranking up WD simply over-constrains the weights and hurts optimization instead of helping it.

<center>
  <div class="post-image-pair">
    <img src="{{ '/assets/img/25-11-30/train_validation_loss_WD.png' | relative_url }}" alt="Training and validation loss comparison">
    <img src="{{ '/assets/img/25-11-30/wd_lr_decay_v3.png' | relative_url }}" alt="Weight decay comparison with a constant learning rate">
  </div>
  <figcaption>
    <a id='figure2'>Figure 2. WD on Constant LR</a>
  </figcaption>
  <br>
</center>


Taken together, these experiments show that **in LLM training, WD works hand in hand with LR scheduling to sustain optimization progress, rather than serving its traditional role of preventing overfitting**.


## Conclusion

Weight Decay is best understood through two complementary lenses:

- **Statistical perspective:** WD turns pure data-fitting (MLE) into **MAP estimation** with a **Gaussian prior**, constraining the hypothesis space so the model does not overfit noisy or limited data.
- **Optimization perspective:** In large-scale single-epoch runs like LLM pretraining, WD interacts with **learning rate decay** to preserve gradient scale and keep optimization moving all the way to the end of training.

Depending on the training regime, the exact same penalty term either acts as a prior that reins in model flexibility or as a partner to LR scheduling that keeps training momentum alive.


---

It has been a while since I wrote a conceptual deep-learning post. Going forward, I plan to write more about familiar techniques whose deeper mechanics are worth unpacking. Thanks for reading!


## References

* Bishop, Christopher M. Pattern Recognition and Machine Learning. New York :Springer, 2006. ([Original Book](https://www.microsoft.com/en-us/research/wp-content/uploads/2006/01/Bishop-Pattern-Recognition-and-Machine-Learning-2006.pdf))
* Andriushchenko, Maksym, et al. "Why do we need weight decay in modern deep learning?." ICLR (2023). ([Paper](http://proceedings.mlr.press/v70/finn17a/finn17a.pdf))
* Stanford CS336 Lecture 3 ([Youtube](https://www.youtube.com/watch?v=ptFiH_bHnJw&list=PLoROMvodv4rOY23Y0BoGoBGgQ1zmU_MT_&index=3))
