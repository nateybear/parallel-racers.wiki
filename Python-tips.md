# Multiprocessing: Pool
python is a bit sensitive when it comes to parallelism, but it is powerful and flexible .  The [`pool`](https://docs.python.org/3/library/multiprocessing.html#multiprocessing.pool.Pool) object in the [`multiprocessing`](https://docs.python.org/3/library/multiprocessing.html) package is the primary way to spawn child processes under a master process, which is what we want to do when we parallelize a program across multiple cores.  Note that the way you must write your program actually differs on Windows vs. Linux/Mac OS.  Linux/Mac is less sensitive and can accept code as written for Windows, but not vice versa.  So I will discuss how to program in parallel using this package on Windows, since it will also work on other OS.  Feel free to read the [`documentation`](https://docs.python.org/3/library/multiprocessing.html) further to understand the differences.

Call the multiprocessing `Pool` package.  Also import `functools` so we can freeze objects passed to arguments of our parallelized function into the function signature, generating a partial function.  This is useful because only our iterable input should be passed to the parallelized function under `Pool.map`, but this still allows us to explicitly pass objects to all the child processes.

```python
from multiprocessing import Pool
import functools
```
Now define our function to be parallelized.  This replaces a `for-loop` and takes an iterable input (e.g. a python list).
```python
def par_inner_function(input1,input2,iterable):
    ## operations performed in parallel for each element of iterable, using input1 and input2
    return output
    ## returns a list of outputs corresponding to each element of iterable
```
The iterable should be mapped into the parallelized function under `Pool.map` in an outer function.  For multiple iterables, we can use `Pool.starmap` (check the [documentation](https://docs.python.org/3/library/multiprocessing.html#multiprocessing.pool.Pool)) or simply package iterables together into a single iterable (e.g. a list of tuples) and unpack it inside the inner function.  But first, we freeze any non-iterable inputs other into the inner function, generating a partial function.  This is better practice than referring to globally defined objects for the non-iterable inputs without explicitly passing them to the inner function.
```python
def outer_function(n_processes,input1,input2,iterable):
    ## freeze inputs other than iterable into partial function, so they can be distributed to each child process
    partial_par_inner_function = functools.partial(par_inner_function,input1,input2)
    ## call Pool and map iterable into partial parallelized function
    with Pool(n_processes) as p:
        output_all = np.vstack(p.map(partial_par_inner_function,iterable))
    return output_all
```
The outputs of Pool.map reside in a list (unlike the output of base python's map function--a map object--which must be coerced to a list).  So if the inner function returns a numpy array with every iteration, the mapped function will generate a list of numpy arrays, which can be easily worked-with (e.g. I used `np.vstack` to create a matrix over the list of 1D arrays in my example).

The critical thing is that all operations should be defined within functions in the preamble of your program.  We only actually call these operations subject to the following conditional:
```python
if __name__ == '__main__':
    n_processes = 20
    ## define input1,input2 and iterable through some function nested into the outer-function above
    ## or define them globally, here and call as inputs to the outer-function
    output_all = outer_function(n_processes,input1,input2,iterable)
``` 
Ultimately, you should call all operations through a series of nested functions or a sequence of functions subject to the conditional above.  The objects `input1`,`input2` and `iterable` need to be defined either in one of the nested functions or subsequent to the `if __name__ == '__main__'` conditional, if defined globally.  If any operations are actually called prior to the `if __name__ == '__main__'` conditional, those operations will be performed with every iteration on the child processes.  Obviously this will dramatically slow down your program, often taking longer than a serial `for-loop` and completely defeating the point of parallelism.

# Just-in-time compilation

## `jax`
[Read the docs.](https://jax.readthedocs.io/en/latest/jax-101/02-jitting.html).  First, import `jax` and `jnp` (jax's numpy variant):
```python
import jax
import jax.numpy as jnp
``` 
Converting existing code in base-python and numpy to jax is very easy.  Replace any `np` (numpy) call with `jnp`, for example 
```python
np.mean(X)
``` 
becomes
```python
jnp.mean(X)
``` 
Having defined the function we want to jit compile:
```python
def a_function(in):
    ## stuff
    return out
``` 
we will now tell `jax` to jit-compile our function:
```python
a_function_jitted = jax.jit(a_function)
``` 
When we actually call the function, we need to tell `jax` to `block_until_ready()` due to `jax's` asynchronous execution model.
```python
out = a_function_jitted(in) 
``` 

## `numba`
[Read the docs.](https://numba.readthedocs.io/en/stable/user/jit.html)  First, import `jit`:
```python
from numba import jit
``` 
Add the `@jit()` decorator immediately preceding any user-defined function (in base python and/or numpy) you would like to jit-compile.  For example,
```python
@jit()
def jitted_function(input):
    ## stuff
``` 
Note that numba supports only a limited range of numpy operations.  For example, linear algebra operations are unsupported for tensors of more than two-dimensions (rather than broadcast across additional dimensions as in base numpy).

[List of `numpy` operations supported in `numba`.](https://numba.readthedocs.io/en/0.51.2/reference/numpysupported.html)

# Multithreading
[Many numpy functions are already multithreaded](https://superfastpython.com/multithreaded-numpy-functions/), meaning that they are already internally parallelized by splitting the operation into sequences of instructions (threads) that are fed to the CPU.  On one hand, this means that a single performance of the numpy operation cannot be further sped up by additional multithreading (it is already optimized).  On the other hand, it means you should be conscious of the fact that numpy (and perhaps other packages) are generating multiple threads and thus using multiple cores per CPU process.  If, for example, you are taking an inverse of a large matrix, you may find that numpy generates many threads to accomplish this.  And so if this inverse is taken within a multiprocessing.pool environment where the pool spawns multiple subprocesses, you may find that the number of cores used per process multiplied by the number of processes quickly exceeds the CPU capacity and cause the program to stall.  See [example 1](https://rcpedia.stanford.edu/topicGuides/parallelProcessingPython.html), and [example 2](https://stackoverflow.com/questions/30791550/limit-number-of-threads-in-numpy).  In situations like this, it is best to control the number of threads used by numpy (and other packages that also multithread) in addition to controlling the number of subprocesses spawned by the pool.  To limit the maximum number of threads, you should write something like the following (before importing numpy):
```python
import os

# set number of CPUs to multithread on
ncore = "6"

# set environment variables
# have to set these before importing numpy and other packages
os.environ["OMP_NUM_THREADS"] = ncore
os.environ["OPENBLAS_NUM_THREADS"] = ncore
os.environ["MKL_NUM_THREADS"] = ncore
os.environ["VECLIB_MAXIMUM_THREADS"] = ncore
os.environ["NUMEXPR_NUM_THREADS"] = ncore

import numpy as np
from multiprocessing import Pool
```
