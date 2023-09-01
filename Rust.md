# Threading the Likelihood

## Julia

When you start up the Julia process, use `julia --threads=N` to spin up extra threads, and you can even use `--threads=auto` to use as many threads as there are available cores. Implementing threading in Julia is easiest using the `@threads` macro. You simply add it to a for loop where you loop through all the observations in the dataset and calculate the likelihood:
```julia
# a is a vector of mileages, i is a vector of replace/no replace
out = zeros(length(a))
@threads for idx in eachindex(a)
    out[idx] = calc_likelihood(a[idx], i[idx])
end
```

### Eco VM (40 cores? Mix of types?)
[[https://github.com/nateybear/parallel-racers/blob/main/rust_out_VM_julia.png]]

### Nate's M2 (8 cores)
[[https://github.com/nateybear/parallel-racers/blob/main/rust_out_nate-m2_julia.png]]

No, this is not a mistake. Windows has to incur significant overhead to communicate between threads, and this likelihood is a communication-intensive function call. Mac/Linux have much lower overhead to manage threads. This is a pathological case to showcase the weakness of the Windows VM. On top of it all, the M2 chip seems to perform much better in single-threaded mode than the Windows VM CPUs.

