We implement a simulated multinomial choice problem to test the multithread/process capabilities of the VM, utilizing loops, vector and broadcast operations and/or just-in-time compilation, at times and depending on language. [Multinomial choice scripts](/nateybear/parallel-racers/tree/main/multinomial).

Separately, we implement a fake version of the Rust problem (dynamic model of bus engine replacement), in which we perform value function iteration once, given a guess of parameters, to calculate choice-specific value functions and conditional choice probabilities (CCPs).  Then given fake data and our CCPs, we compute the total log likelihood across observations. Excluding the contraction mapping, the Rust likelihood calculation is effectively a binomial choice problem.  [Rust scripts](/nateybear/parallel-racers/tree/main/rust).

# Multinomial Choice Assumptions

100,000 consumers $i$, each with an observed scalar individual characteristic $W_i$ (e.g. income).

10 product choices $j$, each with scalar product characteristic $X_j$ (e.g. price).

We assume that there is an unobserved consumer-specific component of the indirect utility, $S_i$. We assume that $S_i$ is i.i.d normal and use 1,000 simulation draws $S_{is}$ for each consumer to form the simulated-likelihood. 

Given parameters, $\beta = (\beta_0, \beta_1, \beta_2, \beta_3)$, the indirect utility for the $i$-th consumer and the $j$-th product and the $s$-th simulant is given by, 

$U_{ijs} = \beta_0 + (\beta_1 + \beta_2 W_i + \beta_3 S_{is}) X_j + \varepsilon_{ijs}$. 

Where $\varepsilon_{ijs}$ is the idiosyncratic component, which is assumed to be distributed according to a type 1 extreme value distribution.

We draw $(X_j, W_i, S_{is})$ for each of the individuals and products, generate a vector of fake consumer choices, and assume fixed parameter values. Then we measure the time it takes to compute conditional choice probabilities (CCPs) for each consumer-choice pair, integrating-out simulants (using the 1000 draws of $S_{is}$), as well as the total log-likelihood given the fake choices.

# julia

With julia we can take advantage of its outstanding broadcast methods to implement the choice probability calculation as a single operation on a three-dimensional array (aka a tensor). So we generate the individual level data $W$, as a $N\times 1\times 1$ vector. Then we generate the product characteristics, $X$, as a $1\times J \times 1$ vector. Last, we generate the $S$ simulation draws as a $1 \times 1 \times S$ vector. Then, the expression
```julia
CCPs = @. exp(β[1] + X * (β[2] + β[3] * W + β[4] * S))
```
generates a $N\times J \times S$ array where each element $ijs$ contains $e^{U_{ijs}}$. To compute the choice probability for each person $i$ and simulation draw $s$, we normalize across the second dimension, $J$, as so:
```julia
CCPs = CCPs ./ sum(CCPs, dims = 2)
```
And then we average across the third dimension, $S$, to get the choice probability for each $i$ and $j$:
```julia
CCPs = mean(CCPs, dims = 3)
```

When we move to the parallelized version, we make a few adjustments to how the code runs. In short, we need to choose two of these things to send to every worker process, and then one of these things becomes the thing that we iterate over in the `@distributed` for loop. $X$ and $S$ are smaller than $W$, so we'll make $W$ the thing that we loop over, since we don't have to send it to the worker processes (and this saves memory). The code is essentially the same, but now we are looping over $W$ on the outside:
```julia
@sync @distributed for w in eachrow(W)
    # same code as before...
end
```

# python

## Broadcast and `jit` compilation

The base implementation in python is nearly identical to that in julia: broadcast operations over three-dimensional tensors.  However, this implementation by default is slower than in julia because julia ``jit`` compiles these operations automatically, while python does not.

`numpy` vector and broadcast operations are precompiled to optimized C code and already benefit from implicit parallelization.  So they apparently cannot be additionally multithreaded.  In addition, `np.exp` (and other vectorized power functions with operator `**`, which are compiled by `numpy`) do not perform well with high dimensional tensors. However, one can speed up calculation time for the three-dimensional implementation, such that its performance is comparable to that of julia by telling python to use [just-in-time (jit) compilation](https://en.wikipedia.org/wiki/Just-in-time_compilation).

Several python packages jit compile numpy operations.  [`jax`](https://jax.readthedocs.io/en/latest/jax-101/02-jitting.html) is very flexible and easily converts numpy functions to machine code for jit compilation.  [`numba`](https://numba.readthedocs.io/en/stable/user/jit.html) does the same thing, differently, and is said to be somewhat faster than `jax`, depending on whether they are respectively told to compile to GPU or CPU (easy to control within your program, check the respective documentation).  However, `numba` is less flexible.  For example, `numba` does not support axis calls in `numpy` functions other than sum (e.g. `np.mean(array,axis=1)`), nor does it support matrix multiplication of arrays with dimension larger than 2.  So a three-dimensional problem like this is inconvenient to program in `numba`, whereas it is easier to convert existing code to jit compilation with `jax` and potentially speed it up significantly.  For example, our base python implementation uses broadcast operations over `numpy` arrays to compute CCPs in three dimensions (interaction of product characteristics with observed and unobserved consumer heterogeneity) and form the log-likelihood, while the `jax` implementation jit compiles the same function.  The base python implementation takes about 30 seconds due to exponentiating a large three-dimensional tensor; the jit-compiled version of the same operation takes 3.8 seconds. 

## Exponents of Large, High-Dimensional Tensors

As mentioned above, for some operations such as taking exponents, `numpy` faces a lot of overhead when vectorizing an operation over a high-dimensional array.  Case in point: only about 10 of the 30 seconds in the base python implementation are due to the broadcast matrix arithmetic used to form utility, while the vast majority of the remaining 20 seconds are due to taking the exponential of that three-dimensional object. So even though the broadcasting is fast, what we're doing to the high-dimensional array is not.  So we have to be careful in python when working with high dimensional tensors and certain functions.  It can help to test alternative approaches.  In many cases (not including this one), especially with simple matrix algebra (e.g. `matmul`, broadcast operations over vectors/matrices/tensors, including tensor products), it will be faster to work with high-dimension arrays and broadcasting.  But in other cases (including this one and other random coefficient logit models with individual data, and lots of data) it may be helpful to loop over a dimension (here, probably simulants if the number of simulants is far less than the number of consumers) and reduce the dimensionality of the object on which the problematic function is operating, even though it means doing the calculations many times-over, for each slice.  In either case, jit-compiling the operations can speed things up dramatically.

To demonstrate the overhead issues with vectorized power functions, including `np.exp`, we ran some simple tests ([code](https://github.com/nateybear/parallel-racers/blob/main/speed_comps/samples_for_presentation/np_exp_v_math_exp.py)).  We draw a vector of one million random numbers from $U[0,1]$ in `numpy` and take exponentials of each element of the vector in three different ways.  First, we use `np.exp` which is designed to exponentiate entire arrays (the use of the power operator ** compiles to numpy and vectorizes in the same way).  Second we use math.exp, a base python function that can only apply to scalars, while iterating over indices using python's `map` function, which "works as an iterator to return a result after applying a function to every item of an iterable."  So in a sense, this is a serial implementation, however `map` effectively "manually vectorizes" the function onto the iterable.  Third, we perform a true serial implementation, using a for-loop to iterate over indices.  We run each exponentiation method 100 times on the length-million vector and compute the average run time for each method.  The results are:

```
np.exp time over 100 runs, 10^6 draws: 10.19 milliseconds
mapped math.exp time over 100 runs, 10^6 draws: 0.00026 milliseconds     
for-loop math.exp time over 100 runs, 10^6 draws: 339.47 milliseconds
```

The "manually vectorized" `map` implementation is the fastest by orders of magnitude, even though it comes from an iterator.  Here, it is 39,000 times faster than the implicitly parallelized `np.exp` function.  And it is 1.3 million times faster than the true serial (for-loop) implementation.

## Serial

A "serial" implementation (without jit compilation) of the multinomial choice problem further demonstrates the inefficiency of `np.exp` on a large (1 billion data points) three-dimensional array.  In the serial implementation, we iterate over consumers (the longest dimension: 100,000). We compute the CCPs (where the exponent arises) for each consumer-choice-simulant using 2D matrices (generated by broadcast) of interactions between consumer $i$'s scalar characteristic, product features (10 choices) and individual heterogeneity (1,000 simulants per consumer).  After integrating out simulants, the likelihood is calculated over consumers and choices.  In the first serial implementation, we use python's `map` function. This implementation takes only about 11 seconds: far less than the 30 seconds for the three-dimensional, full-broadcast version with no iteration.  However, this implementation using `map` is in a way "manually vectorizing" the likelihood calculation function over consumers.  So it is not truly a serial implementation.  As demonstrated by the example above, an implementation using a for-loop over consumers would take much longer (so long that we have not tried computing it).  And even that would not be a *true* serial implementation, which would necessitate looping over each of the one billion data points.

## Parallel

Moving to the parallelized version, we still omit the jit compilation and utilize python's `Pool` package in the `multiprocessing` library.  See the [python tips](/nateybear/parallel-racers/wiki/Python-tips) section of the wiki for general `multiprocessing.Pool` usage guidelines.  The structure of the program will be the same as the serial implementation above (so the two implementations are directly comparable, other than the parallel version processing on multiple cores).  We need to again pick an iterable (as in a for-loop), so we will again iterate over the consumer attribute array $W$ and continue to broadcast operations over $X$ and $S$ for every $i \in W$.  In place of a for-loop, we define a function to be parallelized.  This function accepts the iterable (a list of the consumer characteristics in $W$) as input, along with other inputs (e.g. $X$, $S$, fake consumer choices) which we freeze into the function signature (such that the list iterable is the only object passed into `Pool.map`).  Then the parallelized function sends segments of the iterable, along with objects frozen into the function signature (this behavior is similar to `@distributed` julia), to the worker processes to be resolved.  The implementation using `multiprocessing` takes about 1.1 seconds on 20 cores.

Note that jit compilation and manual parallelization can be combined (further note: both [`jax`](https://github.com/jax-ml/jax/discussions/20312) and [`numba`](https://numba.pydata.org/numba-doc/dev/user/parallel.html) also have automatic parallelization methods, which are also worth exploring). For example (regarding manual parallelization), see [here](https://jax.readthedocs.io/en/latest/multi_process.html) and [here](https://stackoverflow.com/questions/76536601/jax-vmap-vs-pmap-vs-python-multiprocessing) for `jax` and [here](https://numba.discourse.group/t/numba-with-multiprocessing/1118) for `numba`.  However, the performance gains from doing this (if any) will depend on your situation and approach.  For example, jit compiling the likelihood calculation for each consumer with `numba` and parallelizing the loop over the 100,000 consumers with multiprocessing takes about 4.6 seconds on 20 cores.  This is because the likelihood calculation for each consumer is really fast already, while the time-consuming thing is the loop over consumers (which is sped up dramatically in parallel). So the `numba` overhead only slows things down when jit-compiling the inner likelihood calculation.

# Matlab 

Matlab's implementation is similar to Julia's. For a ``realistic'' serial implementation, the data structures and use of tensor operations are nearly identical to the Julia example above. For the parallelized implementation, instead of using a distributed macro (@distributed) we simply replace a standard for loop (over the $W$ structure) with Matlab's [parfor](https://www.mathworks.com/help/parallel-computing/parfor.html). In addition to the built-in parallel for loop implementation there is [parfeval](https://www.mathworks.com/help/parallel-computing/parallel.pool.parfeval.html) which applies a user defined function over a set of inputs in parallel. 

Note. The parallel toolbox is required to use both parfor and parfeval. This toolbox is included on the VM and academic licenses, however it may not be available across every system you may use.  

