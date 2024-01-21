# Multiprocessing: Pool
python is a bit sensitive when it comes to parallelism, but it is powerful and flexible, once you know how to control it.  The [`pool`](https://docs.python.org/3/library/multiprocessing.html#multiprocessing.pool.Pool) object in the [`multiprocessing`](https://docs.python.org/3/library/multiprocessing.html) package is the primary way to spawn child processes under a master process, which is what we want to do when we parallelize a program across multiple cores.  Note that the way you must write your program actually differs on Windows vs. Linux/Mac OS.  Linux/Mac is less sensitive and can accept code as written for Windows, but not vice versa.  So I will discuss how to program in parallel using this package on Windows, since it will also work on other OS.  Feel free to read the [`documentation`](https://docs.python.org/3/library/multiprocessing.html) further to understand the differences.

```python
from multiprocessing import Pool
import functools
```


# Just-in-time compilation

## `jax`

## `numba`