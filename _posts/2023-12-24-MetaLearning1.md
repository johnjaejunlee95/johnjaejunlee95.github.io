---
layout: distill
title: "[Conceptual Background] Meta Learning (1) - Few-Shot Learning"
date: 2023-12-24 00:00:00 +0000
authors:
  - name: Jae-Jun Lee
    affiliations:
      name: UNIST
bibliography: blogs.bib
comments: true
hidden: false
tags: [Meta-Learning, Few-Shot Learning]
mathjax: true
_meta: >
  <meta name="twitter:card" content="summary">
  <meta name="twitter:title" content="[Conceptual Background] Meta Learning (1) - Few-Shot Learning">
  <meta name="twitter:description" content="I have been meaning to write an introduction to meta-learning for a while. Over the past few years, meta-learning has been a major topic at top-tier conferences and, given how fast AI moves, it has enjoyed a remarkably long run. Perhaps because of that maturity, standalone meta-learning research feels somewhat saturated today, and it has become harder to grow the &quot;pie&quot; with meta-learning papers alone. Even so, the underlying idea remains just as relevant. Foundation models like LLMs and LMMs have to handle a huge range of tasks, often through few-shot learning, which in a broader sense is a form of meta-learning. You do not need to memorize every meta-learning algorithm, but knowing how to frame problems and design training in this paradigm opens up a much wider set of modeling choices.">
---

<div>I have been meaning to write an introduction to meta-learning for a while. Over the past few years, meta-learning has been a major topic at top-tier conferences and, given how fast AI moves, it has enjoyed a remarkably long run. Perhaps because of that maturity, standalone meta-learning research feels somewhat saturated today, and it has become harder to grow the "pie" with meta-learning papers alone.
<br><br> Even so, the underlying idea remains just as relevant. Foundation models like <highlight style="color: red">LLM/LMM</highlight> have to handle a huge range of tasks, often through few-shot learning, which in a broader sense is a form of meta-learning.
  <br><br> That is why I think meta-learning, and few-shot learning in particular, is still worth understanding well. You do not need to memorize every algorithm in the literature, but knowing how to frame problems and set up training in this paradigm opens up a much wider set of approaches.</div>



### 0. What is Meta Learning?
Meta-learning is often summarized as "learning to learn," which is close to how people pick up new skills. As we move through the world, we build on past experience instead of starting from scratch every time. Nobody needs to teach us every detail from A to Z for us to make reasonable guesses about something new (aside from completely unfamiliar things, of course). Think of a child who cannot tell an apple from a dog at first: after seeing just a few examples of each, they pick up on what defines both and can recognize new apples and dogs right away. Before long, they can even make sense of an unfamiliar fruit or a similar-looking animal. Humans generalize from experience, and meta-learning tries to bring that same flexibility into deep learning.

### 1. Few-Shot Learning
How does this kind of learning translate to training AI models?

Start by thinking about standard supervised deep learning. Typically, a model needs large numbers of labeled images for every class, as shown in <a href='#figure1'>Figure 1</a>. That setup leaves the model prone to overfitting, and improving generalization usually comes down to collecting even more diverse data. Because data is always limited, scaling up collection is expensive and often impractical. "[Few-Shot Learning](https://en.wikipedia.org/wiki/Few-shot_learning)" emerged as one way to train models more efficiently, closer to how humans adapt from limited examples.

<center>
  <img class="post-image" style="--post-image-width: 680px;" src="{{ '/assets/img/23-12-24/supervised_learning.png' | relative_url }}"> <br>
  <figcaption>
    <a id='figure1'>Figure 1. Fundamental Process of Supervised Learning</a>
  </figcaption>
  <br>
</center>



In simple terms, few-shot learning means learning from only a handful of examples at a time, within each episode or epoch. One common misconception is that the model is trained on a tiny dataset overall. In reality, you still draw from a full dataset, but each training step only exposes the model to a small slice of it. Because of that, the training setup looks slightly different from standard supervised learning. To follow how it works, you need two building blocks: the $N$-way $K$-shot configuration, and the split between a Support Set ($S$) and a Query Set ($Q$).

#### 1.1 $N$-Ways $K$-Shots

Here, $N$ is the number of classes sampled from the full dataset (<a href='#figure2'>Figure 2</a>), and $K$ is the number of examples drawn for each of those classes. Suppose your dataset has 100 classes and you run a 5-way 1-shot experiment: in each episode, you randomly pick 5 classes out of the 100 and pull 1 image from each.

<center>
  <img class="post-image" src="{{ '/assets/img/23-12-24/n_ways_k_shots.png' | relative_url }}">
  <br>
  <figcaption>
    <a id='figure2'>Figure 2. Example of N-ways K-shots</a>
  </figcaption>
</center>

#### 1.2 Support Set ($S$) and Query Set ($Q$)

First, it helps to think of $S$ and $Q$ as a paired unit. In the literature, this pair is called an <b>episode</b> or a <b>task</b>, which is why few-shot learning is also known as <b>episodic learning</b>. During training, each batch consists of sampled episodes rather than standalone images.

Within an episode, $S$ provides the data used to adapt the model, while $Q$ serves to evaluate how well that adaptation worked. If this split feels abstract at first, <a href='#figure3'>Figure 3</a> makes it concrete.

<center>
  <img class="post-image" style="--post-image-width: 680px;" src="{{ '/assets/img/23-12-24/support_query.png' | relative_url }}">
  <figcaption>
    <a id='figure3'>Figure 3. An example of utilizing a support set and a query set.</a>
  </figcaption>
  <br>
</center>


On the left side of <a href='#figure3'>Figure 3</a>, you can see how $S$ and $Q$ are constructed. $S$ enters training together with its class labels, much like a mini supervised-learning step, and follows the $N$-way $K$-shot setup. $Q$ is then passed to the adapted model without revealing its labels so we can score its predictions.

One detail worth noting: $Q$ shares the same $N$ classes as $S$, so it is always $N$-way, but it does not have to be $K$-shot. You can include more than $K$ examples per class in the query set; in practice, 15 examples per class is a common choice.

You will also often hear $S$ described as the seen data and $Q$ as the unseen data for that task. Since the whole point of few-shot learning is performing well on unseen examples, the evaluation and parameter updates are driven by the loss on $Q$.

#### 1.3 Wrap-up

Putting all the pieces together, a few-shot training loop runs as follows:

1. **Sample a task ($S$, $Q$) under the $N$-way $K$-shot setting.**
2. **Adapt the model on $S$ using your chosen method.**
3. **Evaluate the adapted model on $Q$.**
4. **Compute the loss from the evaluation in step 3.**
5. **Update the model parameters using that loss.**
6. **Repeat steps 1-5 across training epochs.**

Training episodically changes what the model has to learn because class indices shift from task to task. In <a href='#figure2'>Figure 2</a>, "car" might be class 1 in one episode, then class 2 or class 3 in the next. Instead of memorizing a fixed mapping from images to label IDs, the model learns how to distinguish classes on the fly. That makes it much better equipped to handle brand-new tasks and improves generalization.

As a side note, modern LLMs and LMMs rely heavily on few-shot and zero-shot learning (I plan to write a separate post on zero-shot learning when I get the chance). Their real appeal comes from performing well across a wide range of situations rather than mastering a single fixed benchmark. Training them to adapt from a few examples, or none at all, directly serves that goal. I will explore this connection more closely in a future post on LLMs and LMMs.



### *Future Series

Trying to explain each concept thoroughly made this post longer than I expected. I originally planned to cover all of meta-learning in a single article, but there turned out to be much more ground to cover. Rather than stretching this post any further, I will pause here and continue with a series on meta-learning approaches, algorithms, and why they matter. Thanks for reading!
