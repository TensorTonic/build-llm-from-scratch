![Build an LLM from Scratch](images/banner.svg)

<div align="center">

# Build an LLM from Scratch

![Exercises](https://img.shields.io/badge/exercises-45-1fc16b) ![Stages](https://img.shields.io/badge/stages-6-1fc16b) ![Libraries](https://img.shields.io/badge/Python%20%7C%20NumPy%20%7C%20PyTorch-CPU%20only-1fc16b) ![GPU](https://img.shields.io/badge/GPU-not%20needed-0a0a0a) ![Python](https://img.shields.io/badge/python-3.9%2B-lightgrey) ![License](https://img.shields.io/badge/license-MIT-lightgrey)

**[Quick start](#quick-start)** · **[The exercises](#the-exercises)** · **[How the checker works](#how-the-checker-works)** · **[FAQ](#faq)**

</div>

Build an LLM from Scratch is a set of 45 hands-on exercises for building a small GPT-style language model one component at a time. You write the tokenizer, the attention step, the pieces of a transformer block, a small autograd engine, the optimizers and the decoding rules as small functions, run one command, and a checker on your laptop tells you which test cases pass and why the others fail. No GPU is needed.

A language model is much easier to understand once you have written each part yourself and seen it pass tests on its own. Every exercise has the same function signature as a problem on [TensorTonic](https://www.tensortonic.com/study-plans/language-modeling-from-scratch), so a solution that passes here can be submitted there against hidden tests.

![The checker running in a terminal](images/checker.svg)

## Table of Contents

- [Quick start](#quick-start)
- [The exercises](#the-exercises)
- [What an exercise looks like](#what-an-exercise-looks-like)
- [How the checker works](#how-the-checker-works)
- [Repository layout](#repository-layout)
- [Who this is for](#who-this-is-for)
- [FAQ](#faq)
- [Where to go next](#where-to-go-next)
- [Contributing](#contributing)

## Quick start

You need Python 3.9 or newer. The requirements file installs NumPy and PyTorch, the CPU build of PyTorch is enough, and nothing in this repository downloads a model.

```bash
git clone https://github.com/TensorTonic/build-llm-from-scratch.git
cd build-llm-from-scratch
pip install -r requirements.txt
```

This command shows every exercise and your progress.

```bash
python3 check.py
```

Open `01_tokens_and_embeddings/01_word_count/exercise.py`, fill in the function, and check it.

```bash
python3 check.py 01
```

| Command | What it does |
| --- | --- |
| `python3 check.py` | Runs all 45 exercises and prints PASS, FAIL or TODO for each |
| `python3 check.py 09` | Runs one exercise and prints every test case |
| `python3 check.py attention` | Runs one stage |
| `python3 check.py list` | Lists the exercises |
| `python3 check.py --solutions` | Checks the reference solutions that ship with stage 1. Add a number from 01 to 07 to check one |

Each exercise uses the same library as its problem on the site, which is plain Python for 13 exercises, NumPy for 18 and PyTorch for 14. The checker loads NumPy and PyTorch only when they are installed, so you can start the plain Python exercises with no packages at all and the NumPy exercises with only NumPy. The PyTorch exercises need both PyTorch and NumPy, because the checker compares tensor values through NumPy. When a package is missing, checking that exercise on its own reports an error.

## The exercises

![Six stages, 45 exercises](images/roadmap.svg)

Each row is one exercise. The exercise name opens its folder in this repository, the Library column says which library the exercise uses, and the last column goes to the same problem on TensorTonic, where it runs against hidden tests and comes with a full explanation.

### Stage 1: Tokens and embeddings

A model reads integer IDs and vectors, so text has to be converted first. You count words, train a byte-pair-encoding tokenizer and apply its merges, pad sequences into a batch, and write the two position encodings that tell a model where each token sits. This stage ships with reference solutions.

| # | Exercise | Library | Submit it on TensorTonic |
| --- | --- | --- | --- |
| 01 | [Word count dictionary](01_tokens_and_embeddings/01_word_count/) | Python | [TensorTonic problem](https://www.tensortonic.com/problems/word-count-dict) |
| 02 | [Train a BPE tokenizer](01_tokens_and_embeddings/02_train_bpe/) | Python | [TensorTonic problem](https://www.tensortonic.com/problems/cs336-l01-train-byte-pair-encoding) |
| 03 | [Apply ranked BPE merges](01_tokens_and_embeddings/03_apply_bpe_merges/) | Python | [TensorTonic problem](https://www.tensortonic.com/problems/cs336-l01-apply-bpe-merge-ranks) |
| 04 | [Pad sequences into a batch](01_tokens_and_embeddings/04_pad_sequences/) | NumPy | [TensorTonic problem](https://www.tensortonic.com/problems/pad-sequences) |
| 05 | [One-hot encoding](01_tokens_and_embeddings/05_one_hot/) | NumPy | [TensorTonic problem](https://www.tensortonic.com/problems/one-hot-encoding) |
| 06 | [Sinusoidal positional encoding](01_tokens_and_embeddings/06_positional_encoding/) | NumPy | [TensorTonic problem](https://www.tensortonic.com/problems/positional-encoding) |
| 07 | [Rotary position embeddings](01_tokens_and_embeddings/07_rope/) | PyTorch | [TensorTonic problem](https://www.tensortonic.com/problems/cs336-l03-rotary-query-key-embeddings) |

### Stage 2: Attention

Attention is the step where each token gathers information from the tokens before it. You compute batched attention scores, write a softmax that survives large inputs, build the causal mask that hides the future, and finish with grouped-query attention.

| # | Exercise | Library | Submit it on TensorTonic |
| --- | --- | --- | --- |
| 08 | [Batched attention scores](02_attention/08_attention_scores/) | PyTorch | [TensorTonic problem](https://www.tensortonic.com/problems/cs336-l02-einsum-attention-scores) |
| 09 | [Numerically stable softmax](02_attention/09_softmax/) | NumPy | [TensorTonic problem](https://www.tensortonic.com/problems/softmax-function) |
| 10 | [Causal masking](02_attention/10_causal_mask/) | NumPy | [TensorTonic problem](https://www.tensortonic.com/problems/causal-masking) |
| 11 | [Causal grouped-query attention](02_attention/11_grouped_query_attention/) | PyTorch | [TensorTonic problem](https://www.tensortonic.com/problems/cs336-l03-causal-grouped-query-attention) |

### Stage 3: The transformer block

A transformer block surrounds attention with normalization, a feed-forward network and dropout. These exercises cover the layers inside the block one at a time, and the last one estimates how much compute a training run costs.

| # | Exercise | Library | Submit it on TensorTonic |
| --- | --- | --- | --- |
| 12 | [Linear layer forward pass](03_transformer_block/12_linear_forward/) | Python | [TensorTonic problem](https://www.tensortonic.com/problems/linear-layer-forward) |
| 13 | [Xavier initialization](03_transformer_block/13_xavier_init/) | Python | [TensorTonic problem](https://www.tensortonic.com/problems/xavier-initialization) |
| 14 | [RMSNorm forward pass](03_transformer_block/14_rmsnorm/) | PyTorch | [TensorTonic problem](https://www.tensortonic.com/problems/cs336-l03-rmsnorm-forward) |
| 15 | [GELU activation](03_transformer_block/15_gelu/) | NumPy | [TensorTonic problem](https://www.tensortonic.com/problems/gelu) |
| 16 | [Multi-layer perceptron forward pass](03_transformer_block/16_mlp_forward/) | PyTorch | [TensorTonic problem](https://www.tensortonic.com/problems/autograd-l07-mlp-forward) |
| 17 | [Parameter-matched SwiGLU block](03_transformer_block/17_swiglu/) | PyTorch | [TensorTonic problem](https://www.tensortonic.com/problems/cs336-l03-parameter-matched-swiglu) |
| 18 | [Dropout in training mode](03_transformer_block/18_dropout/) | NumPy | [TensorTonic problem](https://www.tensortonic.com/problems/dropout-training) |
| 19 | [Training FLOP estimator](03_transformer_block/19_flop_estimator/) | Python | [TensorTonic problem](https://www.tensortonic.com/problems/cs336-l02-training-flop-estimator) |

### Stage 4: Loss and gradients

A model learns by measuring its error and pushing that error back through every operation. You start with bigram counts and cross-entropy, then build the parts of a small autograd engine and check its gradients against finite differences.

| # | Exercise | Library | Submit it on TensorTonic |
| --- | --- | --- | --- |
| 20 | [Bigram probabilities with add-one smoothing](04_loss_and_gradients/20_bigram_probabilities/) | NumPy | [TensorTonic problem](https://www.tensortonic.com/problems/bigram-probabilities) |
| 21 | [Cross-entropy loss](04_loss_and_gradients/21_cross_entropy/) | NumPy | [TensorTonic problem](https://www.tensortonic.com/problems/cross-entropy-loss) |
| 22 | [Finite-difference derivative](04_loss_and_gradients/22_finite_difference/) | NumPy | [TensorTonic problem](https://www.tensortonic.com/problems/autograd-l01-finite-difference-derivative) |
| 23 | [Scalar expression graph](04_loss_and_gradients/23_expression_graph/) | Python | [TensorTonic problem](https://www.tensortonic.com/problems/autograd-l02-build-expression-graph) |
| 24 | [Topological sort of a computation graph](04_loss_and_gradients/24_topological_sort/) | Python | [TensorTonic problem](https://www.tensortonic.com/problems/autograd-l05-topological-sort) |
| 25 | [Reverse-mode autodiff](04_loss_and_gradients/25_reverse_mode_autodiff/) | NumPy | [TensorTonic problem](https://www.tensortonic.com/problems/autograd-l05-reverse-mode-autodiff) |
| 26 | [Shared-path gradient accumulation](04_loss_and_gradients/26_shared_path_gradients/) | NumPy | [TensorTonic problem](https://www.tensortonic.com/problems/autograd-l06-shared-path-gradient-accumulation) |
| 27 | [Local vector-Jacobian rules](04_loss_and_gradients/27_local_vjp_rules/) | Python | [TensorTonic problem](https://www.tensortonic.com/problems/autograd-l05-local-vjp-rules) |
| 28 | [Backward rules for exponentials and powers](04_loss_and_gradients/28_exp_power_backward/) | NumPy | [TensorTonic problem](https://www.tensortonic.com/problems/autograd-l06-exp-power-backward) |
| 29 | [Gradient check of an autodiff graph](04_loss_and_gradients/29_gradient_check/) | NumPy | [TensorTonic problem](https://www.tensortonic.com/problems/autograd-l05-autodiff-gradient-check) |

### Stage 5: Training

Training is a loop that draws batches, computes gradients and updates the weights without letting the updates blow up. You write the batch generator, a full training step, Adam and AdamW, three learning rate schedules, gradient clipping and accumulation, and a memory estimate for mixed precision.

| # | Exercise | Library | Submit it on TensorTonic |
| --- | --- | --- | --- |
| 30 | [Shuffled mini-batch generator](05_training/30_batch_generator/) | NumPy | [TensorTonic problem](https://www.tensortonic.com/problems/batch-generator) |
| 31 | [One full SGD training step](05_training/31_sgd_step/) | PyTorch | [TensorTonic problem](https://www.tensortonic.com/problems/autograd-l08-sgd-training-step) |
| 32 | [Train a tiny MLP](05_training/32_train_tiny_mlp/) | PyTorch | [TensorTonic problem](https://www.tensortonic.com/problems/autograd-l08-train-tiny-micrograd-mlp) |
| 33 | [Adam optimizer step](05_training/33_adam/) | NumPy | [TensorTonic problem](https://www.tensortonic.com/problems/adam-optimizer) |
| 34 | [AdamW with decoupled weight decay](05_training/34_adamw/) | NumPy | [TensorTonic problem](https://www.tensortonic.com/problems/adamw-optimizer) |
| 35 | [Warmup and linear decay schedule](05_training/35_warmup_linear_decay/) | Python | [TensorTonic problem](https://www.tensortonic.com/problems/warmup-decay-lr) |
| 36 | [Cosine annealing schedule](05_training/36_cosine_annealing/) | Python | [TensorTonic problem](https://www.tensortonic.com/problems/cosine-annealing-lr) |
| 37 | [Warmup-stable-decay schedule](05_training/37_warmup_stable_decay/) | PyTorch | [TensorTonic problem](https://www.tensortonic.com/problems/cs336-l11-wsd-learning-rate) |
| 38 | [Gradient clipping by global norm](05_training/38_gradient_clipping/) | NumPy | [TensorTonic problem](https://www.tensortonic.com/problems/gradient-clipping) |
| 39 | [Gradient accumulation equivalence](05_training/39_gradient_accumulation/) | PyTorch | [TensorTonic problem](https://www.tensortonic.com/problems/cs336-l02-gradient-accumulation-step) |
| 40 | [Mixed-precision training memory](05_training/40_memory_accountant/) | Python | [TensorTonic problem](https://www.tensortonic.com/problems/cs336-l02-training-memory-accountant) |

### Stage 6: Generation and evaluation

A trained model has to be measured and then used. You compute perplexity, score multiple-choice answers by likelihood, run one attention decode step with a KV cache, and implement speculative sampling so that it keeps the output distribution exact.

| # | Exercise | Library | Submit it on TensorTonic |
| --- | --- | --- | --- |
| 41 | [Perplexity](06_generation_and_evaluation/41_perplexity/) | Python | [TensorTonic problem](https://www.tensortonic.com/problems/perplexity-computation) |
| 42 | [Conditional perplexity](06_generation_and_evaluation/42_conditional_perplexity/) | PyTorch | [TensorTonic problem](https://www.tensortonic.com/problems/cs336-l12-conditional-perplexity) |
| 43 | [Multiple-choice scoring by likelihood](06_generation_and_evaluation/43_multiple_choice_scoring/) | PyTorch | [TensorTonic problem](https://www.tensortonic.com/problems/cs336-l12-multiple-choice-likelihood) |
| 44 | [Attention decode step with a KV cache](06_generation_and_evaluation/44_kv_cache_decode/) | PyTorch | [TensorTonic problem](https://www.tensortonic.com/problems/cs336-l10-kv-cache-decode-step) |
| 45 | [Exact speculative sampling](06_generation_and_evaluation/45_speculative_sampling/) | PyTorch | [TensorTonic problem](https://www.tensortonic.com/problems/cs336-l10-speculative-sampling) |

The roadmap behind these exercises has 48 topics, and a few of them are practice-on-site only because they have no local exercise here. Those include [scaled dot-product attention](https://www.tensortonic.com/problems/la-scaled-attention), [multi-head attention](https://www.tensortonic.com/problems/dl-multi-head-attention), [layer normalization](https://www.tensortonic.com/problems/dl-layer-normalization), the [full decoder block](https://www.tensortonic.com/problems/dl-decoder-block), the [softmax and cross-entropy gradient](https://www.tensortonic.com/problems/calculus-softmax-ce-gradient) and [temperature, top-k and top-p sampling](https://www.tensortonic.com/problems/inference-token-sampling). [docs/all-topics.md](docs/all-topics.md) has the full topic list with a reading link and a practice link for each one.

## What an exercise looks like

Every exercise folder holds three files. `README.md` states the task with a worked example, `cases.json` holds the test inputs and the expected outputs, and `exercise.py` is the file you edit. This is the starter for exercise 09, the numerically stable softmax.

```python
import numpy as np


def softmax(x: list) -> np.ndarray:
    # TODO: return overflow-safe softmax probabilities over the last axis of x
    pass
```

A first attempt often applies `np.exp` to the raw scores. That version is correct on small inputs and returns NaN once the scores get very large or very small, and the checker shows which cases caught it.

```text
02_attention/09_softmax  Numerically stable softmax
  PASS  a single logit   [a NumPy array of shape (1,) and dtype float64]
  PASS  integer logits with a tie   [a NumPy array of shape (4,) and dtype float64]
  FAIL  logits near 1000 overflow a plain exponential
        result[0]: expected 0.0473388, got nan (3 of 3 values differ)
  FAIL  logits near -1000 underflow to zero over zero
        result[0]: expected 0.689672, got nan (3 of 3 values differ)
  FAIL  rows on very different scales in a 2 by 3 input
        result[1][0]: expected 0.244728, got nan (3 of 6 values differ)
  PASS  one row keeps its two-dimensional shape   [a NumPy array of shape (1, 5) and dtype float64]
  PASS  one column gives a probability of one per row   [a NumPy array of shape (3, 1) and dtype float64]
  4 of 7 cases passed
```

Each case is named after the bug it exists to catch, so a failing line tells you where to look.

## How the checker works

![How the checker tests an exercise](images/how-it-works.svg)

`python3 check.py` exits with status 0 only when every selected exercise passes, so it also works in a script. The checker imports your `exercise.py`, calls your function once per case with the inputs stored in `cases.json`, and compares what you return with the stored expected output. Exercise 03 has two functions, `encode` and `decode`, and each of its cases names the one it calls. Exercise 30 asks for a generator, and the checker collects everything it yields before comparing. PyTorch tensors and NumPy arrays are compared by shape, kind of dtype and value within a small tolerance, and the exercises whose README names an exact dtype also require that dtype. Numbers, strings, lists, tuples, sets and dictionaries are compared piece by piece, and the first difference is reported with its position. Where a float is expected, most exercises require a Python `float`, so convert a one-element tensor or a NumPy `float32` before you return it.

Three more things are checked. Your function must return a value, all the cases of an exercise together must finish within 60 seconds, and your function must leave its inputs unchanged, including a gradient that is already stored on an input tensor. Exercises 15, 31 and 32 also search the text of your file for names their task rules out, which are SciPy in exercise 15 and autograd in exercises 31 and 32. Each exercise runs in its own process, so a crash or an endless loop in one exercise does not stop the others.

The expected outputs come from reference solutions that were compared with the references behind the matching TensorTonic problems, so the two agree on what a correct answer is. The cases in this repository are new, and the hidden tests on the site are different inputs.

A PASS means the function is correct on the cases here. It says nothing about speed, and passing 45 separate functions is a different thing from having a model that trains. [docs/how-the-checker-works.md](docs/how-the-checker-works.md) has the details.

## Repository layout

```text
build-llm-from-scratch/
├── check.py                          the one command you run
├── 01_tokens_and_embeddings/         7 exercises
│   └── 01_word_count/
│       ├── README.md                 the task, an example, the cases and a hint
│       ├── exercise.py               the file you edit
│       └── cases.json                test inputs and expected outputs
├── 02_attention/                     4 exercises
├── 03_transformer_block/             8 exercises
├── 04_loss_and_gradients/            10 exercises
├── 05_training/                      11 exercises
├── 06_generation_and_evaluation/     5 exercises
├── solutions/                        reference solutions for stage 1
├── checker/
│   ├── cli.py                        the command line
│   ├── run_one.py                    runs one exercise in its own process
│   ├── compare.py                    compares your result with the expected one
│   └── codec.py                      reads tensors, arrays and tuples from cases.json
├── docs/
│   ├── how-the-checker-works.md
│   ├── faq.md
│   └── all-topics.md                 48 topics with reading and practice links
└── images/
```

## Who this is for

These exercises are for anyone who has used language models and wants to know what happens inside one.

- If you are a **student**, go through the stages in order and write each component before you move to the next.
- If you are **preparing for interviews**, the attention, transformer block and training stages cover the LLM coding questions that come up most often.
- If you already **work with LLMs**, use the tables as a checklist and implement the parts you have only ever called from a library.

You need to be comfortable with Python and know the basics of NumPy arrays. The PyTorch exercises use tensors, indexing and a little autograd, and every exercise README lists the ideas it relies on.

## FAQ

### How do I practice building an LLM without a GPU?

Clone this repository and run `python3 check.py`. A tokenizer, an attention step, an optimizer update and a decoding rule are all algorithms, and each one can be written and tested as a small function on a laptop CPU. The exercises use arrays with a few hundred numbers at most, so a check takes seconds.

### Do the exercises download or train a real model?

No. Each exercise passes small lists, arrays or tensors to one function. The largest computation in the repository is a short training loop on a tiny network in the training stage.

### What order should I do them in?

Do them in number order, because the stages follow the path of data through a model and later exercises assume the earlier ideas. If you only have an hour, exercises 02, 09, 21 and 33 cover a tokenizer, the softmax, the loss and an optimizer.

### Does a PASS here mean my solution passes on TensorTonic?

It should, because the function signatures match and the local references agree with the site references. The site runs more cases than this repository does, so an edge case that is missing here can still fail there.

### Where are the solutions?

Stage 1 has reference solutions in [solutions/](solutions/). For the later exercises, each README has a hint, and the linked TensorTonic problem has the full explanation.

More questions are answered in [docs/faq.md](docs/faq.md).

## Where to go next

Once the exercises pass, the [Build a Tiny GPT from Scratch](https://www.tensortonic.com/projects/tiny-gpt-from-scratch) project puts the components together into one model that you train end to end. The guide [How to Build an LLM from Scratch](https://www.tensortonic.com/guides/build-an-llm-from-scratch) walks through the same six stages in prose, with the checks to run when you join the pieces and the mistakes to avoid.

After a tiny GPT, these are the directions a production model takes after pretraining. Each row has an explanation and something to build.

| Direction | Read | Build |
| --- | --- | --- |
| Scale the same model up | [FlashAttention](https://www.tensortonic.com/llm-internals/flash-attention) | [Language Modeling from Scratch](https://www.tensortonic.com/study-plans/language-modeling-from-scratch) |
| Fine-tune a pretrained model | [LoRA](https://www.tensortonic.com/llm-internals/lora), [QLoRA](https://www.tensortonic.com/llm-internals/qlora) | [Fine-Tune an LLM](https://www.tensortonic.com/projects/llm-finetuning) |
| Align a model with preferences | [RLHF](https://www.tensortonic.com/llm-internals/rlhf), [DPO](https://www.tensortonic.com/llm-internals/dpo) | [DPO from Scratch](https://www.tensortonic.com/projects/dpo-from-scratch) |
| Serve a model quickly | [KV cache](https://www.tensortonic.com/llm-internals/kv-cache), [PagedAttention](https://www.tensortonic.com/llm-internals/paged-attention) | [Build an LLM Inference Server](https://www.tensortonic.com/projects/llm-inference) |
| Shrink a model | [Quantization](https://www.tensortonic.com/llm-internals/quantization) | [Quantize a Language Model to 4 Bits](https://www.tensortonic.com/projects/quantization-from-scratch) |
| Ground a model in documents | [RAG](https://www.tensortonic.com/llm-internals/rag) | [RAG from Scratch](https://www.tensortonic.com/projects/rag-from-scratch) |

The [Language Modeling from Scratch](https://www.tensortonic.com/study-plans/language-modeling-from-scratch) study plan continues into scaling laws, distributed training, inference systems and alignment, and the [LLM Internals](https://www.tensortonic.com/llm-internals) pages explain the techniques used in production models.

To study the architecture on its own, the [Implement a Transformer from Scratch](https://www.tensortonic.com/guides/implement-a-transformer-from-scratch) guide explains how to build the original Transformer layer by layer, and the [How to Fine-Tune an LLM](https://www.tensortonic.com/guides/how-to-fine-tune-an-llm) guide explains how to adapt a pretrained model to a new task.

## Contributing

Bug reports and new exercises are welcome. [CONTRIBUTING.md](CONTRIBUTING.md) explains how an exercise is structured and how to test one.

## License

MIT
