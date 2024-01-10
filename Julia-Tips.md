The official docs on distributed computing in Julia are [here](https://docs.julialang.org/en/v1/manual/distributed-computing/), and all of the primary functionality is contained in the standard library's `Distibuted` module. I will give the overview, and you can refer to the official documentation/StackOverflow/Google for more detail. 

# Managing Worker Processes

You can start Julia with multiple processes by running `julia -p XXX` when you start Julia, where XXX is the number of processes you want. You can also add them after you have started Julia, by using the `addprocs` function:
```julia
using Distributed
addprocs(4) # add four additional workers processes
```
All workers in Julia are uniquely identified by a number. You can see which worker processes are active with the `workers` function, and you can get the total number of worker processes with the `nworkers` function:
```julia
workers() # returns a Vector{Int}
```
You can stop workers by using the `rmprocs` function, to which you pass a list of numbers of the processes that you want to stop:
```julia
rmprocs([3,4]) # removes the workers named "3" and "4"
```

# Code Loading in Workers

In Julia, you have to *explicitly* send code to worker processes, unlike in Python or Matlab. This is done using the `@everywhere` macro:
```julia
@everywhere begin
    using Statistics                # load a module
    A = 3                           # define a variable
    colmeans(x) = mean(x, dims = 2) # define a function
end
```
One way to manage this is to write a script called `workers_init.jl` or some such that contains all the code you want to load in your workers, and then include it with one simple line:
```julia
@everywhere include("workers_init.jl")
```
NOTE: The global random number generator (RNG) is shared between worker processes, so if you write
```julia 
@everywhere X = randn(1000)
```
then the variable `X` will have the exact same values in every worker process. Handy!

# Parallel Computation 

The workhorse of parallel computation in Julia is the [`@distributed`](https://docs.julialang.org/en/v1/stdlib/Distributed/#Distributed.@distributed) macro. It is used as such:
```
@distributed [reducer] for var in range
    body
end
```
Here is what this means:
- `range` is a vector or something that you are iterating over. The macro will take this vector and split it into `nworkers()` number of chunks, and send each chunk to a different worker process.
- `body` is what is executed for each `var` in `range`. *This code will be executed in a worker process, so reference the code loading seciton to ensure the code in `body` exists in your workers.*
- The worker processes will then send the results back as a chunk to the main process. If you include a `reducer`, then it will be called to process the results together as you would typically understand a reducer to work. *If you do not include a reducer, then nothing will be returned!*

NOTE: `@distributed` runs async by default, which means that your code will return immediately and then run in the background. In order to wait for `@distributed` to run and then receive the result, you will want to use the `@sync` macro in front of it:
```
@sync @distributed [reducer] for var in range
    body
end
```

### Two Examples of Reducers

To compute the sum of the things in your loop, use the `(+)` reducer:
```julia
@sync @distributed (+) for i in 1:100
    i ^ 2
end
```

To return a vector mapping each element in your `range`, use the `vcat` reducer:
```julia
@sync @distributed vcat for i in 1:100
    i^2
end
```

## Extras

### Shared Arrays

You can use the [`SharedArrays`](https://docs.julialang.org/en/v1/manual/distributed-computing/#man-shared-arrays) module to create arrays that are shared across processes (instead of copying arrays across processes). The preference for copying over `SharedArray` usage is that it's easier to shoot yourself in the foot with a `SharedArray`. For example, the second reducer example could also be written as
```julia
@everywhere using SharedArrays
out = SharedArray{Int}((100,))
@sync @distributed for i in 1:100
    out[i] = i^2
end
@show out # same as before
```
In this code it's possible to create race conditions, though, whereas in the `vcat` reducer code it's impossible to create a race condition.

### Julia GPU

The [`JuliaGPU`](https://juliagpu.org/) organization has done a lot of work to create abstractions for things that look and behave like normal Julia arrays but are actually stored and running on GPUs. There's a long way to go with this but it has a promising future.

### Asynchronous Programming

Julia also has advanced facilities for a type of async programming called [cooperative multitasking](https://en.wikipedia.org/wiki/Cooperative_multitasking) (also called [green threading](https://en.wikipedia.org/wiki/Green_thread)), based on the `Task` mechanism. You can read about this [here](https://docs.julialang.org/en/v1/manual/asynchronous-programming/). It is particularly useful if you are doing a lot of HTTP requests in your code. Otherwise, it's in the category of "interesting but not directly related to numerical programming."

### The Unreasonable Effectiveness of Multiple Dispatch

Not parallel-related, but [this talk](https://www.youtube.com/watch?v=kc9HwsxE1OY&t=54s) from a core Julia contributor is commonly referenced as a foundational talk for understanding how Julia works and how to use it effectively. For one more nugget, see [this blog post](https://invenia.github.io/blog/2019/11/06/julialang-features-part-2/) about trait-based dispatch in Julia.