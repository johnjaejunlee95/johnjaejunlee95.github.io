---
layout: distill
title: "[Conceptual Background] Meta Learning (2) - Approaches"
date: 2024-01-02 00:00:00 +0000
authors:
  - name: Jae-Jun Lee
    affiliations:
      name: UNIST
bibliography: blogs.bib
comments: true
hidden: false
tags: [Meta-Learning, Few-Shot Learning, MAML, Reptile, MatchingNet, ProtoNet]
mathjax: true
_meta: >
  <meta name="twitter:card" content="summary">
  <meta name="twitter:title" content="[Conceptual Background] Meta Learning (2) - Approaches">
  <meta name="twitter:description" content="In the previous post, I covered why meta-learning emerged and walked through the basics of few-shot learning. Here, I turn to the main meta-learning approaches, summarizing the foundational papers and the core ideas each one introduced. Because so many papers have come out since 2017, covering all of them is impossible, so I focus on the landmark papers and a few I found especially interesting. In the next post, I plan to look at more advanced methods.">
---

<div>In the previous post, I covered why meta-learning emerged and walked through the basics of few-shot learning. Here, I turn to the main meta-learning approaches, summarizing the foundational papers and the core ideas each one introduced.
<br><br>
  Because so many papers have come out since 2017, covering all of them is impossible. Instead, I will focus on the landmark papers and a few I found especially interesting. In the next post, I plan to look at more advanced methods.</div>


## 2. Meta Learning Approaches

The reason I started with few-shot learning in the previous post is that most meta-learning methods build directly on top of that setup. Broadly speaking, meta-learning approaches fall into three families:

- Optimization-based Approach
- Metric-based Approach
- Model-based Approach

Below, I cover the optimization-based and metric-based families along with their landmark papers. I will skip model-based approaches for now; since they show up most often in reinforcement learning, I plan to cover them in a separate post later.

> As you read through each method, keep an eye on how the support set $S$ and query set $Q$ are used during training.



### 2.1 Optimization-based Meta Learning

Optimization-based meta-learning revolves around adapting a model through gradient updates. The natural starting point is [Model-Agnostic Meta-Learning (MAML)](https://arxiv.org/pdf/1703.03400.pdf), published in 2017, the paper that largely popularized modern meta-learning.

#### 2.1.1 MAML

MAML's goal is to move the initial model parameters $\theta$ to a position where a few steps of fast adaptation, or fine-tuning (FT), are enough to solve a new task. Think of someone whose job requires constant travel across Korea: it makes far more sense to live centrally in Daejeon than out on the edges in Busan, Gangneung, or Incheon. In the same way, placing $\theta$ near the center of many tasks makes reaching good solutions across all of them much faster than training on each task separately.

To see how this works mathematically, MAML splits each training iteration into an inner loop (fine-tuning) and an outer loop (updating the initialization)$^*$. <a href='#figure1'>Figure 1</a> shows the intuition alongside the full algorithm.

$^*$ Together, these two nested updates are often referred to as bi-level optimization.

<div class="post-image-pair">
  <img src="{{ '/assets/img/23-03-13/MAML_Diagram.png' | relative_url }}" alt="MAML update diagram">
  <img src="{{ '/assets/img/23-03-13/MAML_algo.png' | relative_url }}" alt="MAML algorithm">
</div>

<center>
  <figcaption>
    <a id='figure1'>Figure 1. Diagram and Algorithm of MAML </a>
  </figcaption>
</center>

Walking through the pseudo-code step by step:

1. Initialize the model parameters $\theta$ (line 1).
2. Sample a batch of tasks $\mathcal{T}$ =($S$,$\mathcal{Q}$ ) ; $\mathcal{T} \sim p(\mathcal{T})$ (line 3).
3. Run $n$ Inner-Loop steps (lines 4-7):  
   1. Apply an SGD update: $\phi = \theta - \alpha\nabla_\theta \mathcal{L}(S;\theta)$ 
   2. For $n \geq 2$, update from $\phi$ rather than $\theta$: $\phi = \phi - \alpha \nabla_\phi \mathcal{L}(\mathcal{S}; \phi)$
4. Run the Outer-Loop update (line 8): 
   1. Evaluate the fine-tuned parameters $\phi$ on $\mathcal{Q}$ and update $\theta$.
   2. $\Rightarrow$ $\theta \leftarrow \theta - \frac{1}{N}\sum_{i=1}^N \nabla_\theta \mathcal{L}_i(\mathcal{Q};\phi) $

5. Repeat steps 2-4 until convergence (lines 2-9).

The subtle part is the outer-loop derivative (the meta-gradient). Although the loss is evaluated on $\mathcal{Q}$ using the fine-tuned weights $\phi$, the outer loop differentiates with respect to the initial weights $\theta$. Expanding this via the chain rule gives:


$$
\begin{aligned} 
\nabla_\theta \mathcal{L}(\mathcal{Q};\phi) &= \frac{\partial }{\partial \theta}\mathcal{L}(\mathcal{Q};\phi) \\
&= \frac{\partial \mathcal{L}(\mathcal{Q};\phi)}{\partial \phi} \frac{\partial \phi}{\partial \theta} \\
&= \nabla_\phi \mathcal{L}(\mathcal{Q};\phi)\nabla_\theta \phi \\ 
&=\nabla_\phi \mathcal{L}(\mathcal{Q};\phi)\nabla_\theta (\theta - \alpha \nabla_\theta \mathcal{L}(\mathcal{S};\theta)) \\
&= \nabla_\phi \mathcal{L}(\mathcal{Q};\phi)(I - \alpha \nabla^2_\theta \mathcal{L}(\mathcal{S};\theta)) \\
\end{aligned}
$$

What this update really does is nudge $\theta$ in a direction that lowers the post-adaptation loss $\mathcal{L}(\mathcal{Q};\phi)$. If the algebra feels abstract, <a href='#figure2'>Figure 2</a> gives a clean geometric picture of how the update moves $\theta$. (Source: [Boyang Zhao's Blog](https://boyangzhao.github.io/posts/few_shot_learning); the notation differs slightly, but you can read the contours directly as the loss.)

<div class="post-image-pair">
  <img src="{{ '/assets/img/23-12-24/maml_task.png' | relative_url }}" alt="MAML update for one task">
  <img src="{{ '/assets/img/23-12-24/maml_task_multi.png' | relative_url }}" alt="MAML update for multiple tasks">
</div>

<center>
  <figcaption>
    <a id='figure2'>Figure 2. Visualization of how MAML updates $\theta$; $\mathcal{D}^{tr}= S, \mathcal{D}^{ts}=Q$ </a>
  </figcaption>
</center>



#### 2.1.2 FOMAML, Reptile

Because MAML's meta-gradient involves a Hessian term ($=\nabla_\theta^2 \mathcal{L}(\mathcal{S};\phi)$), computing it can get expensive. Follow-up methods try to cut that computational overhead while keeping most of MAML's performance.

The first is FOMAML (First-Order MAML). The original MAML paper showed empirically that dropping the Hessian altogether, effectively assuming $\nabla_\theta^2 \mathcal{L}(\mathcal{S};\phi) = 0$, barely hurts accuracy. As shown in <a href='#figure3'>Figure 3</a>, FOMAML simply copies the gradient direction that reduces $\mathcal{L}(\mathcal{Q};\phi)$ at the fine-tuned point $\phi$ and applies it directly to $\theta$. The authors note that this works well in part because ReLU activations cause second derivatives to vanish locally. Geometrically, FOMAML relies on the assumption that the local loss landscape around $\theta$ points in roughly the same descent direction as the one around $\phi$.



<center>
  <img class="post-image" style="--post-image-width: 580px;" src="{{ '/assets/img/23-12-24/fomaml_task.png' | relative_url }}"> <br>
  <br>
  <figcaption>
    <a id='figure3'>Figure 3. Visualization of how FOMAML updates $\theta$</a>
  </figcaption>
  <br>
</center>

Next is [Reptile](https://arxiv.org/pdf/1803.02999.pdf), introduced by OpenAI in 2018, which can be viewed as a simpler cousin of FOMAML. Unlike MAML, Reptile does not split each task into separate $S$ and $Q$ sets. Instead, it samples a batch of tasks, fine-tunes on each one, and then nudges the initialization $\theta$ toward the fine-tuned parameters $\phi$ using the vector difference $(\phi - \theta)$ as the update direction. <a href="#figure4">Figure 4</a> shows both the algorithm and its update geometry.

<div class="post-image-pair">
  <img src="{{ '/assets/img/23-12-24/reptile.png' | relative_url }}" alt="Reptile algorithm">
  <img src="{{ '/assets/img/23-12-24/reptile_task.png' | relative_url }}" alt="Reptile update direction">
</div>

<center>
  <figcaption>
    <a id="figure4">Figure 4. Overview of Reptile Algorithm and Visualization of how Reptile updates $\theta$</a>
  </figcaption>
  <br>
</center>




Because the paper's notation differs slightly from MAML's, here is the loop written in the same terms:

1. Initialize the model parameters $\theta$.
2. Sample $N$ tasks $\mathcal{T}_i$ ($\mathcal{T}_i \sim p(\mathcal{T})$, batch size = $N$).
3. Inner Loop: fine-tune on each task $\mathcal{T}_i$ to obtain $\phi_i$.
4. Outer Loop: move $\theta$ toward the average fine-tuned weights: $\theta \leftarrow \theta + \frac{\beta}{N}\sum_{i=1}^N (\phi_i - \theta)$.
5. Repeat steps 2-4.

Surprisingly, this simple update produces an expected meta-gradient closely aligned with MAML's. Much of the Reptile paper is dedicated to proving mathematically why it behaves similarly to MAML and FOMAML. Here I am only covering the intuition, though I would like to walk through those proofs in a future post.

#### 2.1.3 Wrap-up

Optimization-based meta-learning adapts models in a few-shot setting purely through gradient updates. Its biggest strength is generality: as long as a model is trained with gradients, you can apply the same framework across classification, regression, and reinforcement learning without redesigning the architecture.

### 2.2 Metric-based Meta Learning

Metric-based meta-learning takes a different route, training models by comparing distances in an embedding space. Each class carries semantic structure, and classification comes down to measuring how close a query representation is to the support representations, much like a learned version of $k$-NN. Classic papers in this line include Matching Network, Prototypical Networks, and Relation Network; below, we will walk through the first two (keeping the few-shot setup from the previous post in mind).

#### 2.2.1 Matching Network

[Matching Network](https://arxiv.org/pdf/1606.04080.pdf) is one of the pioneering papers in metric-based meta-learning. To appreciate its design, remember the era it came out in: seq2seq models with attention (which later paved the way for the Transformer) had just arrived, shifting focus from isolated features to context-aware representations. Matching Network brought that same attention perspective to few-shot classification by comparing encoder features in context.

<center>
  <img class="post-image" style="--post-image-width: 680px;" src="{{ '/assets/img/23-12-24/matching.png' | relative_url }}">
  <figcaption>
    <a id="figure5">Figure 5. Overview of Matching Network Algorithm</a>
  </figcaption>
</center>

Rather than starting with the training loop, the paper begins by defining the model's prediction directly:


$$
C_{\mathcal{S}}(\hat{\textbf{x}}) = P(y|\hat{\textbf{x}}, S) = \sum_{i=1}^k a(\hat{\textbf{x}}, \textbf{x}_i)y_i \; \;\; \text{where} \; \mathcal{S=\{ \text{(}\textbf{x}_i, y_i\text{)}\}_{i=1}^{k}}
$$


Here, an attention kernel $a(\cdot, \cdot)$ weights each support label $y_i$ according to the softmax-normalized cosine similarity between the query $\hat{x}$ and support sample $x$:


$$
a(\hat{x},x) =\frac{\exp(cos(f(\hat{x}), g(x)))}{\sum_{j=1}^k \exp(cos(f(\hat{x}), g(x_j)))}
$$


In other words, the model measures how similar the query $\hat{\textbf{x}}$ is to each support example $\textbf{x}_i$, turns those similarities into attention weights, and produces a weighted vote over the support labels so the prediction leans toward the closest class.

Putting this into the training loop:

1. Encode the support set with $g_\theta$ to obtain feature representations.
2. Encode the query set with $f_\theta$ (typically $f_\theta = g_\theta$).
3. Compute the attention weights between support and query embeddings $\rightarrow  a(\cdot, \cdot)$.
4. Predict the query label via $C_\mathcal{S}$.

Unlike later few-shot methods, early meta-learning papers often reached for LSTMs to capture episode-level context. Matching Network follows this trend with Full Context Embeddings (FCE), which enrich both $g$ and $f$ using LSTMs:

- Embedding $g$
  - $g \rightarrow $ bidirectional LSTM, $g' \rightarrow$ CNN (feature extractor) 
  -  $g(x_i, \mathcal{S})= \overrightarrow{h}\_i + \overleftarrow{h}\_i + g^\prime (x_i) $ 
  - $\overrightarrow{h}_i,\overrightarrow{c}\_i = \text{LSTM}(g^{\prime} (x_i), {\overrightarrow{h}}\_{i-1},  {\overrightarrow{c}}\_{i-1})$ ,  $\overleftarrow{h}_i,\overleftarrow{c}\_i = \text{LSTM}(g^{\prime} (x_i), {\overleftarrow{h}}\_{i+1},  {\overleftarrow{c}}\_{i+1})$
- Embedding $f$
  - $f \rightarrow$ LSTM, $f' \rightarrow$ CNN (feature extractor) 
  - $f(\hat{x}, \mathcal{S}) = \text{attLSTM}(f^\prime(\hat{x}), g(\mathcal{S}), K) $

$\Rightarrow$ Across $k$ processing steps:

1. $\hat{h}\_k,  c_k = \text{LSTM}(f^\prime (\hat{x}), [h\_{k-1}, r\_{k-1}], c\_{k-1}) $​
2. $h_k = \hat{h}_k + f^\prime(\hat{x})$
3. $r\_{k-1} = \sum\_{i=1}^{\|\mathcal{S}\|}a(h\_{k-1}, g(x\_i))g(x\_i)$
4. $a(h\_{k-1}, g(x\_i)) = \text{softmax}(h^\text{T}\_{k-1}g(x_i))$

Adding the LSTM lets each embedding condition on the rest of the support set rather than encoding images in isolation. On simpler benchmarks like Omniglot, the boost is small, but on harder datasets like $mini$-ImageNet, FCE yields a clear improvement.



#### 2.2.2 Prototypical Networks

Next up is [Prototypical Networks](https://arxiv.org/pdf/1703.05175.pdf) (ProtoNet). Much of the subsequent metric-based meta-learning literature builds on ProtoNet rather than Matching Network.

To get straight to the point, ProtoNet classifies queries by computing the Euclidean distance between each query's feature vector and a class prototype. In <a href="#figure6">Figure 6</a>, each $c_n$ marks the prototype for class $n$, formed simply by averaging the support set embeddings of that class. A new query is then assigned to whichever prototype lies closest. Here is the setup in notation matching the paper:

- Notation:
  - Support Set $\mathcal{S}\_{n}= \\{ (x\_{n,j}^s, y\_{n,j}^s) \\}\_{j=1}^{K}$,  Query Set $\mathcal{Q}\_{n}= \\{ (x\_{n,j}^q, y\_{n,j}^q) \\}\_{j=1}^{Q}$​ 
  - $K$: number of support examples per class ($K$-shot)
  - $Q$: number of query examples per class 
  - $c_n$: prototype of class $n$ $\rightarrow$ $\\{c_1,\dots,c_N \\}$ ($N$: $N$-way)
  - $f_\theta$: model parameterized by $\theta$ (feature extractor or backbone network)
  - loss $\mathcal{L}(\mathcal{D},c,\theta) = \frac{1}{\|\mathcal{D}\|}\sum\_{(x,y)\in \mathcal{D}} l(-d(f_\theta(x), c),y)$, \\
    $\rightarrow$ loss function $l(\cdot, \cdot)$: Cross Entropy (CE), $-d(\cdot, \cdot)$: negative Euclidean distance

1. $c_n = \frac{1}{\| \mathcal{S}\_n \|} \sum\_{j=1}^{\| \mathcal{S}\_n \|} f\_\theta (x^s\_{n, j}) \Rightarrow $ Compute the **<mark>prototype vector ${c_n}$</mark>** from the **<mark>support set</mark>**.
2. $\sum\_{n=1}^{N}\mathcal{L}(Q\_{n}, c_n, \theta) \Rightarrow$ Measure the **<mark>Euclidean distance</mark>** between the **<mark>query set</mark>** and each **<mark>prototype $c_n$​</mark>**.
3. $\theta \leftarrow \theta - \nabla\_{\theta}\sum\_{n=1}^{N}\mathcal{L}(Q\_{n}, c_n, \theta)$ $\Rightarrow$ Perform the **<mark>model parameter update</mark>**.



If the notation looks dense at first glance, the whole procedure boils down to four steps:



- Compute one prototype per class by averaging the support set embeddings.
- Compare each query embedding against all prototypes $\Rightarrow$ Logits (final output).
- Compute the cross-entropy loss between the logits and the true query labels.
- Update the backbone parameters using that loss.



<center>
  <img class="post-image" src="{{ '/assets/img/23-12-24/protonet.png' | relative_url }}">
  <figcaption>
    <a id="figure6">Figure 6. Overview of ProtoNet</a>
  </figcaption>
</center>



Notice that ProtoNet has no classification head (no separate linear layer), even though it is solving a classification problem; class scores come directly from distances between feature vectors. Still, the paper shows that squared Euclidean distance can be rewritten as a linear classifier:


$$
-||f_\theta (x) - c_k||^2 = -f_\theta (x)^{\text{T}}\cdot f_\theta(x) +2c_k^{\text{T}}\cdot f_\theta(x) -c_k^{\text{T}}\cdot c_k \\
$$

$$
2c_k^{\text{T}} \cdot f_\theta (x) - c_k^{\text{T}} \cdot c_k = w_k^{\text{T}}f_\theta(x) +b_k \;\; \text{where}\;\; w_k = 2c_k, \; b_k=-c_k^{\text{T}}c_k
$$



This equivalence explains why ProtoNet favors squared Euclidean distance over alternatives like cosine similarity. A common assumption in deep learning classification is that once the backbone extracts a strong representation, a simple linear transformation is all you need on top. Normally that takes the form of a learnable linear head, whereas ProtoNet treats **<mark>Euclidean distance as an implicit linear classifier</mark>**, leaving all the nonlinearity to the backbone network. That mirrors the familiar "backbone → linear layer" pipeline, and the authors likely highlighted the connection because representation learning conventions were still taking shape at the time.

One last bonus of this view: it makes combining MAML with ProtoNet straightforward (Proto-MAML). Because $w_k^{\text{T}}f_\theta(x) +b_k$ behaves like a linear head initialized from the class prototypes, you can fine-tune it directly inside an inner loop:

- Notation:
  - $f_\theta$: backbone network
  - $g_\theta(x_i) = w_{i,k}^{\text{T}}f_\theta(x_i) +b_k$ 
  - Loss $\mathcal{L}(\mathcal{D};\theta) = \frac{1}{\|\mathcal{D}\|}\sum\_{(x,y)\in\mathcal{D}}l(g_\theta(x), y)$

1. **Inner Loop**
   1. Compute prototype $c\_{i,k}$ from support set $\mathcal{S}\_i$.
   2. $\phi  = \theta - \alpha \nabla_\theta \mathcal{L}(\mathcal{S}\_i;\theta)$ 
   3. Repeat for $n$ steps.
2. **Outer Loop**: $\theta \leftarrow \theta - \frac{\beta}{\mathcal{B}}\sum\_{i=1}^{\mathcal{B}}\nabla_\theta \mathcal{L}(\mathcal{Q}_i;\phi)$



This idea appeared in [(fo-)Proto-MAML](https://arxiv.org/pdf/1903.03096.pdf). Even though it was not the main headline of that paper, the authors showed that initializing MAML's linear head with prototypes brings a solid performance gain.



### *Conclusion

With this post, we have covered most of the foundational papers in meta-learning. After this wave of work in 2016 and 2017, meta-learning research expanded rapidly for four or five years. The pace has cooled slightly since then, though papers still appear regularly at top conferences. What has shifted is the focus: rather than studying standalone meta-learning algorithms, more work now applies these ideas elsewhere. With the rise of foundation models, learning effectively from just a few examples feels more relevant than ever.

Next, I am considering writing either paper reviews or conceptual overviews on foundation models (LLMs, LVMs, and related topics), which I have recently started studying. I have not settled on the exact direction yet, so I will spend a bit more time reading and come back with the next post. Thanks for reading!
