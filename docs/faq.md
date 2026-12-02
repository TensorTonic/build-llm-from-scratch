# Frequently asked questions

## Which operating systems work?

The checker is plain Python and uses nothing specific to one operating system, so it should run on macOS, Linux and Windows. The automated check for this repository runs on Linux with Python 3.11.

## Which Python, NumPy and PyTorch versions do I need?

You need Python 3.9 or newer. The starters and the checker were run on Python 3.9.6, and the automated check uses Python 3.11. `requirements.txt` asks for NumPy 1.24 or newer and PyTorch 2.0 or newer, and the CPU build of PyTorch is enough. Nothing here uses CUDA.

## Can I start without installing PyTorch?

Yes. The checker imports NumPy and PyTorch only if they are installed. The exercises marked Python in the README table need no packages, and the ones marked NumPy need only NumPy. The exercises marked PyTorch need both PyTorch and NumPy, because the checker compares tensor values through NumPy. When a package an exercise needs is missing, checking that exercise on its own reports an error.

## Why do the exercises use three different libraries?

Each exercise uses the same library as the matching problem on TensorTonic, so the function you write here can be submitted there unchanged. The early components are short enough for plain Python or NumPy, and the later ones use PyTorch tensors.

## Do I need a GPU or a dataset?

No. Every exercise passes small lists, arrays or tensors to one function, and all of them run on a laptop CPU.

## The checker says my function changed its input. Why does that matter?

A training loop passes the same arrays and tensors to many functions. A function that overwrites its input gives the right answer once and corrupts whatever uses that input next. Work on a copy, or use operations that return a new object.

## My result looks right but one value differs in a late decimal place. What happened?

Comparisons allow a tolerance of 1e-4 by default, and some exercises set their own. A difference larger than the tolerance usually comes from rounding at the wrong step, from float32 arithmetic where the task expects float64 or the reverse, or from a formula that is close without being the same.

## The checker rejected my answer because of its type. Why?

The checker follows the matching problem on the site. Where the site insists on a NumPy array, a tuple or a Python `int`, the local check does too, and the failure message says which type was expected. Where a float is expected, most exercises want a Python `float`, so a one-element tensor or a NumPy `float32` has to be converted before you return it. Where the site is lenient, the exercise turns on a looser comparison. [how-the-checker-works.md](how-the-checker-works.md) lists the rules.

## An exercise uses random numbers. How can my output match?

The README of that exercise says exactly which random calls to make. Dropout receives a seeded NumPy generator from the checker, and the batch generator receives a seed and creates its own generator. If you follow the README, your function draws the same numbers as the reference did.

## Can I add my own test cases?

Yes. `cases.json` is plain JSON. Copy a case, change the arguments, and put the output you expect in `expected`. [CONTRIBUTING.md](../CONTRIBUTING.md) describes the format.

## Why are there solutions for stage 1 only?

The first seven exercises set up the vocabulary, and seeing a finished function helps there. After that, working it out yourself is the point. Each later exercise has a hint, and the linked TensorTonic problem explains the idea in full.

## Does a PASS mean my code is fast?

No. The checker tests correctness on small inputs and measures nothing else.

## Will the 45 functions add up to a working model?

They are separate functions that are tested one at a time, and the repository does not assemble them. The [Build a Tiny GPT from Scratch](https://www.tensortonic.com/projects/tiny-gpt-from-scratch) project is where the components are joined into one model that you train.

## Where do I go after the 45 exercises?

[all-topics.md](all-topics.md) lists all 48 topics of the roadmap with links, including the ones that are practice-on-site only, and the [Language Modeling from Scratch](https://www.tensortonic.com/study-plans/language-modeling-from-scratch) study plan continues from there.
