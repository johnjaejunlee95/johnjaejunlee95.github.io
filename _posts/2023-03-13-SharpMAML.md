---
layout: distill
title: "[Paper Review] Sharp-MAML"
date: 2023-03-13 00:00:00 +0000
description: >
  For my first blog post, I review Sharp-MAML, a paper that combines SAM, a widely studied approach to generalization since 2020, with MAML, one of the foundational meta-learning algorithms. After a brief look at SAM and MAML individually, I walk through how bringing them together works and what it achieves.
authors:
  - name: Jae-Jun Lee
    affiliations:
      name: UNIST
bibliography: blogs.bib
comments: true
hidden: false
tags: [Meta-Learning, MAML, Flat-Minima, SAM]
mathjax: true
_meta: >
  <meta name="twitter:card" content="summary">
  <meta name="twitter:title" content="[Paper Review] Sharp-MAML">
  <meta name="twitter:description" content="For my first blog post, I review Sharp-MAML, a paper that combines SAM, a widely studied approach to generalization since 2020, with MAML, one of the foundational meta-learning algorithms. After a brief look at SAM and MAML individually, I walk through how bringing them together works and what it achieves.">
---

## Sharp-MAML: Sharpness-Aware Model-Agnostic Meta Learning

## 1. What is SAM?
SAM (Sharpness-Aware Minimization) was introduced by Google Research in an ICLR 2021 paper, offering a fresh perspective on generalization in deep learning. It targets two main goals:

* <strong>Improving model generalization by finding flat minima</strong>
* <strong>Increasing robustness to label noise</strong>  

Before getting into the algorithm itself, what does it actually mean to find a flat minimum?

### 1.1 Flat Minima  
Flat minima come up often in discussions of generalization in deep learning. From a loss landscape perspective, a flat region around a minimum usually points to better generalization. By contrast, a sharp minimum may yield strong performance on the training task while generalizing poorly to new data. Figure [1] illustrates this intuition.

![img]({{ '/assets/img/23-03-13/flat_minima.png' | relative_url }}){: .post-image style="--post-image-width: 680px;"}

Figure [1]: <i>Example of Flat minimum & Sharp Minimum</i>

In the first plot (Figure 1) of Figure [1], the loss landscape is shallow and wide; in the second plot (Figure 2), it is deep and narrow. The minimum itself (<highlight style="color: red">red dot</highlight>) may actually have a higher loss in Figure 1 than in Figure 2. Even so, if the trained model lands slightly off the optimum (<highlight style="color: blue">blue dot</highlight>), the loss barely changes in Figure 1 because the basin is gentle.

In Figure 2, the walls are steep, so a small shift away from the minimum causes a sharp jump in loss. Put simply, the **loss gap** between the red dot and the blue dot is **small in Figure 1** and **large in Figure 2**. Because deep learning rarely converges to the exact optimum in practice, a flatter basin gives the model a safer margin for generalization.

*(Note: whether flatness directly drives generalization is still debated. For another perspective, see Li, Hao, et al., "Visualizing the loss landscape of neural nets," Advances in Neural Information Processing Systems 31 (2018). [Paper](https://arxiv.org/abs/1712.09913 "Paper"))*

### 1.2 SAM Algorithm
So how do we steer optimization toward a flatter loss landscape?
Leaving aside the formal derivation, SAM searches for flat minima in four steps:

1. Compute the loss: $$\mathcal{L}_\mathcal{B}$$
2. Step in the <strong>"+"</strong> gradient direction to find a higher-loss neighbor:  $$\hat{\epsilon}(w)\rightarrow$$ $$w_{adv}=w_t+\hat{\epsilon}(w)$$  
(i.e., move toward the local maximum loss)
3. Compute the gradient **at that perturbed point**:
$$g =\nabla\mathcal{L}_\mathcal{B}(w)|_{w+\hat{\epsilon}(w)}$$
4. Apply that gradient to update the **original** weights: $$w_t=w_t-\eta g$$  

> *Steps 2 and 3 rely on a Taylor expansion in the paper's derivation of $$\epsilon$$. Since this post is not a full review of SAM, check out the original paper if you want the details; I hope to cover it in its own post sometime. ([https://arxiv.org/abs/2010.01412](https://arxiv.org/abs/2010.01412))*

At heart, SAM frames training as min-max optimization. Standard gradient descent updates weights via $$w = w - \nabla_w{L(w)}$$, moving opposite the gradient to drop the loss directly. SAM instead takes a temporary ascent step first. Rather than chasing the single lowest point, it looks at the worst loss in the surrounding neighborhood and updates the weights to bring that peak down (see Figure [2]).

Put intuitively, SAM trains the model by pressing down on the highest nearby losses. That pressure smooths out sharp valleys and leaves a flatter loss landscape overall.

![img]({{ '/assets/img/23-03-13/SAM_Algorithm.png' | relative_url }}){: .post-image}

Figure [2]: <i align='left'>SAM Algorithm</i>

Because SAM is an optimization procedure rather than a specific architecture, you can plug it into almost any model like a standard optimizer.

## 2. What is MAML?
MAML (Model-Agnostic Meta-Learning) was introduced in a 2017 paper by Chelsea Finn (then a PhD student) and helped define modern meta-learning. Many readers will already be familiar with it, but I will briefly recap meta-learning and how MAML works before moving on to Sharp-MAML.

### 2.1 Meta-Learning
Meta-learning is closely tied to few-shot learning. Rather than training a model on fixed labels for a single task as in standard supervised learning, meta-learning trains across a distribution of tasks so the model can adapt quickly when it sees a new one. In short, it learns how to learn. (Each task samples **K** examples from each of **N** classes, known as **N-way K-shot**.)

> A basic grasp of few-shot learning makes meta-learning much easier to follow. Since [this blog post](https://zzaebok.github.io/machine_learning/FSL/) explains few-shot learning well, I will point you there instead of repeating it here. For this post, all you really need are the ideas of a Support set and a Query set.

Meta-learning methods generally fall into three families:
- <strong>Model-based</strong> :arrow_right: Relies on a model architecture designed to absorb task information directly
- <strong>Metric-based (non-parametric)</strong> :arrow_right: Learns an embedding space and compares examples by distance
- <strong>Gradient-based (parametric)</strong> :arrow_right: Adapts model parameters through gradient updates

<strong style="font-size: 0.9rem; font-style: normal">In practice, the preferred family depends on the domain:</strong>
- **Computer vision** tasks such as few-shot classification often favor **metric-based** methods.
- **Reinforcement learning** domains such as robotics frequently use **model-based** methods.
- **Gradient-based** methods update model parameters directly, making them flexible across **many domains**.

Like standard learning, meta-learning runs through meta-training, meta-validation, and meta-test phases.

### 2.2 MAML
MAML sits in the gradient-based family. It remains a standard reference in meta-learning because it is simple, works with any gradient-trained model (model-agnostic), and adapts quickly to new tasks. The algorithm revolves around two steps:

* Adapt the initial parameters $\theta$ to each task through fine-tuning and compute the task loss <strong>(Inner-Loop)</strong>
* Update the initial parameters $\theta$ using the gradients of those task losses <strong>(Outer-Loop)</strong>

> Together, these two nested updates form a **bi-level optimization** problem. 

MAML's goal is to place the initialization $\theta$ in a spot where a few gradient steps are enough to perform well on any new task. Figure [3] and the notation below lay out the full loop.

<div class="post-image-pair">
  <img src="{{ '/assets/img/23-03-13/MAML_Diagram.png' | relative_url }}" alt="MAML update diagram">
  <img src="{{ '/assets/img/23-03-13/MAML_algo.png' | relative_url }}" alt="MAML algorithm">
</div>

Figure [3]: <i>Diagram and Algorithm of MAML</i>

<strong>Notation</strong> *(this may differ slightly from other blogs or papers)*:  
- $\mathcal{T_i} = (\mathcal{S_i}, \mathcal{Q_i})$ : Support and Query datasets for task $i$  
- $\theta$ : Initialized parameter  
- $\theta^\prime$ or $\phi$ : Fine-tuned parameter  
- $\nabla \mathcal{L_i}$ : Gradient of the loss evaluated at the fine-tuned parameter  

#### - Inner-Loop & Outer-Loop
The Inner-Loop adapts the model to a specific task through fine-tuning: $\theta^{\prime} = \theta - \alpha \nabla_{\theta} \mathcal{L}(\theta) $ (step 6 on the right side of Figure [3]). This is just standard *Stochastic Gradient Descent* (SGD). In the original MAML paper, fine-tuning runs for 5 steps, with $\theta$ replaced by $\theta^{\prime}$ from step 2 onward. Concretely, the Inner-Loop does three things:
1. Sample a task $\mathcal{T_i}$: ($\mathcal{S_i}$, $\mathcal{Q_i}$) from the task distribution $\mathcal{p(T)}$
2. Run $N$ steps of $\theta^{\prime} ← \theta - \alpha \nabla_{\theta} \mathcal{L}(\theta)$ on $\mathcal{S_i}$ (fine-tuning)
3. Evaluate $\mathcal{L}(\theta^{\prime})$ on $\mathcal{Q_i}$

In plain terms, you fine-tune on the Support set, then check how well those adapted weights generalize by measuring their loss on the Query set.

The Outer-Loop updates the initialization $\theta$ using the average of the Query losses collected across tasks. Crucially, the update is applied not to the fine-tuned weights, but **back at the starting point $\theta$**: $\theta = \theta - \beta \nabla_{\theta} \sum \mathcal{L}(\theta^{\prime}) $ (step 8 in Figure [3]). Walking through the logic:
1. Fine-tune the model on $\mathcal{S_i}$ so it absorbs task-specific information.
2. Evaluate the adapted model on $\mathcal{Q_i}$ to get the task loss.
3. Differentiate that loss with respect to $\theta$ to see how the initialization should move.
4. Average those gradients across $n$ tasks ($i = 1,2,...,n$) and update $\theta$.

Think of the Query loss gradient as a guide pointing toward a better starting position for future tasks. Learning an unseen task from scratch is slow and data-hungry, so MAML adapts briefly on $\mathcal{S_i}$ first and uses the feedback from $\mathcal{Q_i}$ to shape the initialization. Rather than memorizing individual datasets as in standard supervised learning, MAML **learns how to move quickly toward good solutions**. That structure reduces overfitting to any single task and supports fast generalization.

*The main catch is computational cost: differentiating through the Inner-Loop during the Outer-Loop requires second-order derivatives (**Inner-Loop differentiation**, **Outer-Loop differentiation** $\rightarrow$ **Hessian**).*

> From here on:\\
> Inner-Loop = <strong>Fine-tuning</strong>  
> Outer-Loop = <strong>Meta-update</strong>  


## 3. Sharp-MAML?

Sharp-MAML brings these two ideas together by injecting SAM directly into MAML's bi-level optimization.

### 3.1 Problem Formulation & Algorithm

![img]({{ '/assets/img/23-03-13/Sharp-MAML_formulation.png' | relative_url }}){: .post-image style="--post-image-width: 640px;"}

> 1. Apply only during Fine-Tuning: $\alpha_{up} = 0$ & $\alpha_{low} > 0$  
> 2. Apply only during Meta-update: $\alpha_{up} > 0$ & $\alpha_{low} = 0$  
> 3. Apply Both:  $\alpha_{up} > 0$ & $\alpha_{low} > 0$  

Figure [4]: <i>Problem formulation of Sharp-MAML</i>

One piece of notation to keep in mind before reading the updates:  
- The paper interprets SAM's Taylor approximation as biased mini-batch gradient descent (BGD) evaluated at $\theta + \epsilon + \epsilon_m$.
- BGD$(\theta,\epsilon, \epsilon_m) = \theta + \epsilon - \beta_{low} \nabla \mathcal{L}(\theta + \epsilon + \epsilon_m) $ 

As shown on the right side of Figure [4], the authors test three ways to apply SAM inside MAML: only during fine-tuning, only during the meta-update, or in both stages.

Starting with the lower level (fine-tuning): at each adaptation step, the algorithm perturbs the weights to locate a high-loss point in the neighborhood, then steps in the direction that lowers that perturbed loss. The paper writes this as:

- For each task $m$:
- perturbation: $\epsilon_{m}(\theta) = \alpha_{low} \nabla \mathcal{L}(\theta) / \|\|{\nabla \mathcal{L}(\theta)}\|\|_{2}$
- maximum point (=maximum loss): $\theta + \underset{\|\|\epsilon_m\|\|\_{2} \leq \alpha_{low}}{\max} \epsilon_{m}(\theta)$  
- gradient descent: $\tilde{\theta^1} = BGD(\theta, 0, \epsilon_m) = \theta -\beta_{low}\nabla \mathcal{L}(\theta + \epsilon_{m}(\theta))$
- regularizer term: $\frac{\|\| \theta_m - \theta \|\|}{\beta_{low}}$   

The upper level (meta-update) follows the same idea, perturbing the parameters to find the worst nearby loss and descending from there. The difference is that this meta-perturbation is computed using the gradient obtained after fine-tuning:

- (meta) perturbation: $$\epsilon(\theta) = \alpha_{up} \nabla \mathcal{h} / \|\mathcal{h}\|_2$$(→$$\nabla \mathcal{h} = \nabla_{\theta} \sum_{m=1}^{M}\mathcal{L}(\tilde{\theta^1})$$)
- maximum point: $\theta + \underset{\|\|\epsilon_m\|\|\_{2} \leq \alpha_{low}}{\max} \epsilon_{m}(\theta) + \epsilon(\theta)$
- gradient descent: $\tilde{\theta^2} = BGD(\theta, \epsilon, \epsilon_m) = \theta + \epsilon - \beta_{low} \nabla \mathcal{L}(\theta + \epsilon + \epsilon_m)$
- meta-update: $\theta \leftarrow \theta - \beta_{up} \sum_{m=1}^M \nabla_{\theta}\mathcal{L}(\tilde{\theta^2}) $

Figure [5] puts both levels together in pseudo-code.

![image.png1]({{ '/assets/img/23-03-13/Sharp-MAML_algorithm.png' | relative_url }}){: .post-image style="--post-image-width: 640px;"}
Figure [5]: <i>Pseudo-Code for Sharp-MAML</i>

### 3.2 Results

Figure [6] summarizes the benchmark results.

<div class="post-image-pair">
  <img src="{{ '/assets/img/23-03-13/Sharp-MAML_result_1shots.png' | relative_url }}" alt="Sharp-MAML one-shot results">
  <img src="{{ '/assets/img/23-03-13/Sharp-MAML_result_5shots.png' | relative_url }}" alt="Sharp-MAML five-shot results">
</div>

Figure [6]: <i>Results of Sharp-MAML</i>

The numbers were a bit underwhelming. Sharp-MAML brings roughly a 2-3% gain, which feels modest compared to recent meta-learning work. When I first read the paper around May 2022, the reported 5-way 1-shot accuracy sat near 60%, yet when I checked the published version later, it had dropped to 50%. The idea itself makes a genuine contribution, so it is a shame the empirical gains are not larger. If the authors wanted to make a stronger case for generalization, evaluating cross-domain adaptation would also have been well worth including.

Finally, here is my own take on what Sharp-MAML looks like through the lens of the loss landscape.
![img]({{ '/assets/img/23-03-13/Sharp-MAML_Diagram.png' | relative_url }}){: .post-image}

Figure [7]: <i>Loss Landscape of Sharp-MAML</i>

Figure [7] shows a visibly flatter loss landscape than vanilla MAML. Since the original MAML paper emphasized strong generalization, I had wondered whether MAML naturally landed in flat minima. Looking at the landscape, it does not seem particularly flat. That raises the obvious follow-up question: if we flatten MAML's loss landscape, does generalization actually improve? Sharp-MAML points toward an answer. When the landscape is flatter, individual tasks are less likely to get trapped in sharp local minima during fine-tuning or the meta-update, so better generalization makes intuitive sense.

## 4. Conclusion

I came across Sharp-MAML right when I was starting to get interested in flatness alongside meta-learning, so seeing the two connected through a generalization lens stood out to me. Still, because the method stays purely gradient-based, even a neat conceptual twist only goes so far toward addressing the black-box nature of these models. There is clearly room for further work. If you want a deeper look at the paper's technical contributions, the theoretical analysis and appendix are worth reading.

## 5. References

* Abbas, Momin, et al. "Sharp-MAML: Sharpness-Aware Model-Agnostic Meta Learning." International Conference on Machine Learning. PMLR, 2022. ([Paper](https://proceedings.mlr.press/v162/abbas22b/abbas22b.pdf))
* Finn, Chelsea, Pieter Abbeel, and Sergey Levine. "Model-agnostic meta-learning for fast adaptation of deep networks." International conference on machine learning. PMLR, 2017. ([Paper](http://proceedings.mlr.press/v70/finn17a/finn17a.pdf))
* Foret, Pierre, et al. "Sharpness-aware minimization for efficiently improving generalization." arXiv preprint arXiv:2010.01412 (2020). ([Paper](https://arxiv.org/pdf/2010.01412))
* Li, Hao, et al. "Visualizing the loss landscape of neural nets." Advances in neural information processing systems 31 (2018). ([Paper](https://arxiv.org/abs/1712.09913))
