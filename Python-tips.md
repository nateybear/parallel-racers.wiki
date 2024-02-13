# Multiprocessing: Pool
python is a bit sensitive when it comes to parallelism, but it is powerful and flexible .  The [`pool`](https://docs.python.org/3/library/multiprocessing.html#multiprocessing.pool.Pool) object in the [`multiprocessing`](https://docs.python.org/3/library/multiprocessing.html) package is the primary way to spawn child processes under a master process, which is what we want to do when we parallelize a program across multiple cores.  Note that the way you must write your program actually differs on Windows vs. Linux/Mac OS.  Linux/Mac is less sensitive and can accept code as written for Windows, but not vice versa.  So I will discuss how to program in parallel using this package on Windows, since it will also work on other OS.  Feel free to read the [`documentation`](https://docs.python.org/3/library/multiprocessing.html) further to understand the differences.

Call the multiprocessing `Pool` package.  Also import `functools` so we can freeze objects passed to arguments of our parallelized function into the function signature, generating a partial function.  This is useful because only our iterable input should be passed to the parallelized function under `Pool.map`, but this still allows us to explicitly pass objects to all the child processes.

```python
from multiprocessing import Pool
import functools
```

```python
def par_inner_function(input1,input2,iterable):
    ## operations performed in parallel for each element of iterable
    return output
    ## returns a list of outputs corresponding to each element of iterable
```

```python
def outer_function(n_processes):
    ## XX
    XX
    ## XX
```

The most important rule to follow is that all operations should be defined functionally in the preamble of your program.  We only actually call these operations subject to the following conditional:
```python
if __name__ == '__main__':
    n_processes = 20
    output = outer_function(n_processes)
``` 
Here the function should call all operations through a series of nested functions.  XX explain what will happen if you call operations above.

# Just-in-time compilation

## `jax`

## `numba`
[Read the docs.](https://numba.readthedocs.io/en/stable/user/jit.html)  First, import `jit`:
```python
from numba import jit
``` 
Add the `@jit()` decorator immediately preceding any user-defined function you would like to jit-compile.  For example,
```python
@jit()
def jitted_function(input):
    ## stuff
``` 
Note that numba supports only a limited range of numpy operations.  For example, linear algebra operations are unsupported for tensors of more than two-dimensions (rather than broadcast across additional dimensions as in base numpy).

[List of `numpy` operations supported in `numba`.](https://numba.readthedocs.io/en/0.51.2/reference/numpysupported.html)

