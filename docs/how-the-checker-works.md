# How the checker works

`python3 check.py` calls the function in your `exercise.py` with stored inputs and compares the result with a stored expected output. This page explains what is checked and where the limits are.

## One exercise, one process

Each exercise runs in its own Python process with a time limit of 60 seconds for all of its cases together. An exercise that crashes or never returns is reported as an error, and the other exercises still run. When you check a whole stage or the whole repository, up to four exercises run at the same time.

The checker itself needs only the Python standard library. It imports NumPy and PyTorch if they are installed and carries on without them if they are missing, so a plain Python exercise runs with no packages and a NumPy exercise runs without PyTorch. A PyTorch exercise needs NumPy as well, because tensor values are compared through NumPy. An exercise whose cases or starter need a missing package is reported as an error that names the missing module or points you to `pip install -r requirements.txt`. The error text appears when you check that exercise on its own, and the overview of a stage or of the whole repository shows only PASS, FAIL or TODO. When PyTorch is installed, the checker limits it to one thread so that results are the same on every machine.

Your function is called directly, with nothing wrapped around the call. Gradient tracking in PyTorch is left on, which the exercises that call `backward()` depend on. Exercise 30 asks for a generator, so the checker turns the generator your function returns into a list before it compares, and a function that returns a finished list there fails with a message that asks for a generator. Anything your file prints is collected, and the last 4,000 characters are shown above the case results when you check a single exercise.

## What is in cases.json

Every exercise folder has a `cases.json` file with the title, the link to the matching TensorTonic problem, the name of the function to call, the tolerance, and a list of cases. A case has a name, the arguments by name, and either the expected result or the name of the error the function should raise. A case can also name its own function, set its own tolerance, and list more than one accepted answer under `alternatives`. Exercise 03 uses the first of these to check both `encode` and `decode`. Exercise 18 uses `alternatives` because two keep rules for dropout are both correct, and a result passes there when it matches any one of the stored answers.

PyTorch tensors are stored with their values, shape and dtype, and NumPy arrays are stored the same way under a different tag. A tensor can also be stored with `requires_grad` turned on and with a gradient already in `.grad`, which is how exercises 31, 32 and 39 receive parameters that look like the ones in a real training loop. A further flag rebuilds a tensor without contiguous memory, and several PyTorch exercises have a case that uses it. Tuples, sets and dictionaries with keys that are not strings are stored with a small tag so that they come back as the same Python type. Everything else is plain JSON. The function therefore receives exactly the same inputs on every machine.

A few exercises involve random numbers. Exercise 18, dropout, takes a NumPy random generator as an argument. Its cases store only a seed, and the checker builds the generator with `np.random.default_rng(seed)` and passes it in unused. Exercise 30, the batch generator, takes the seed itself and creates its own generator, and exercise 45, speculative sampling, receives its random values as ordinary arguments. The checker never seeds the global random state. The README of each of those exercises says which random calls to make, and following it reproduces the stored output.

The expected results were produced by reference solutions. Stage 1 ships its references under `solutions/`, and the others are not in this repository. Those references were compared with the references behind the matching TensorTonic problems on the local cases and on the site's own inputs.

## How a result is compared

| Expected value | Rule |
| --- | --- |
| Float tensor or float array | The same container type and shape, a float dtype, and every value within the tolerance. NaN matches NaN and infinity matches infinity |
| Integer or bool tensor or array | The same container type and shape, the same kind of dtype, and every value equal |
| Float | A Python `float` within the tolerance, where NaN matches NaN. A NumPy `float64` counts because it is a subclass of `float`. A NumPy `float32`, a tensor with one element, a Python `int` and a `bool` are rejected |
| Integer | A Python `int` with the same value. A `bool` and a NumPy integer are rejected |
| Bool | A Python `bool` with the same value |
| String, None | Equal and of the same type |
| List or tuple | The same type and length, and every item compared by these rules. A list does not pass where a tuple is expected |
| Set | A set or frozenset with exactly the same items |
| Dictionary | The same keys, and every value compared by these rules. The order of the keys is ignored unless the exercise turns on `ordered_keys` |

A PyTorch tensor does not pass where a NumPy array is expected, and an array does not pass where a tensor is expected. The default tolerance is 1e-4, absolute and relative. Some exercises set a tighter or looser one, single cases can set their own, and some exercises require the exact dtype, which the exercise README states.

Three options in `cases.json` adjust these rules for single exercises. `int_as_float` lets a Python `int` pass where a float is expected, and exercises 12 and 36 use it. `exact_float` requires a plain Python `float`, so a NumPy `float64` has to be converted with `float()`, and exercises 22 and 23 use it. `ordered_keys` makes the order of dictionary keys part of the comparison, and exercises 25, 26 and 29 use it.

Some exercises turn on a `loose` option in `cases.json`, because the matching problem on the site is lenient about types and the local check should accept the same answers. With `loose` on, a NumPy scalar, a zero-dimensional array or a tensor with one element passes where a Python `int`, `float` or `bool` is expected, a Python `int` passes where a float is expected, a list and a tuple are interchangeable, a NumPy array passes where a list is expected, a list or a plain number passes where a NumPy array is expected, and integer and float arrays are interchangeable. Shapes, lengths and values are still compared in full.

A failure names the first position that differs, the expected value, the value you returned, and for tensors and arrays how many values differ. When your function raises an exception, the checker prints the error and the lines of your file it came from.

## Other checks

The checker copies the arguments before the call and compares them afterward. A function that returns the right answer and changes an input tensor, array or list in place fails with a message that names the argument. For a tensor the comparison covers the values, the shape, the dtype, the `requires_grad` flag and the gradient stored in `.grad`, so a function that leaves a new gradient on an input or changes an old one fails as well. A random generator argument is exempt, because drawing from it changes its state. Training and decoding code passes the same objects to many functions, so an in-place change is a bug even when the return value is right. The `allow_mutation` option switches this check off for a task that updates an argument in place, and no exercise in this repository uses it at the moment.

A function that returns `None` fails with a reminder to replace the `TODO`.

A case can expect an error through its `raises` field, and it passes when your function raises an error whose type has exactly that name. No case in this repository uses the field at the moment.

Three exercises also have a rule about the text of your file. Exercise 15 rejects a file that contains `scipy`, because the site problem allows only NumPy and the Python standard library. Exercises 31 and 32 reject `.backward(`, `autograd`, `.grad` and `requires_grad`, because their gradients have to be derived by hand. Each of those exercises states the rule in its README. The check is a plain text search over the whole file, so a forbidden name inside a comment counts too, and its message appears once the result itself is right. The format also has a `requires` list for text that must appear, and no exercise uses it at the moment.

## Checking a folder of your own

`python3 check.py --solutions` checks the files under `solutions/`, which hold the reference solutions for exercises 01 to 07, and skips every exercise that has no file there. Asking for one exercise that has no file there, such as `python3 check.py --solutions 09`, prints a short message and exits with an error. Set the `EXERCISE_SOLUTIONS` environment variable to another folder with the same layout and keep the `--solutions` flag to check that folder instead, which is useful when you keep several attempts side by side.

## What the checker cannot tell you

A PASS means the function is correct on the stored cases. The cases are small on purpose, so the checker says nothing about speed or memory use on a real model.

The cases are also a sample. A function can pass them and still be wrong on an input that is not covered. The matching TensorTonic problem runs more cases, including hidden ones.

Floating point results differ slightly between machines and library versions, which is why comparisons use a tolerance.
