# Welcome

# Managing VM

## Terminals

There are multiple terminals available on the VM. If you are a Windows user that is used to CMD prompt or Powershell, those are available. If you are a Unix user that is more comfortable with bash, this is available via the Cygwin terminal.

## Resource Monitoring

It is good practice to monitor the resources your operations are using on the VM, both before parallelization of an operation and after it is parallelized.  This allows the user to observe the incremental memory and processing power demanded from the parallelized operations in addition to other users' concurrent allocations (more on this in sections below).

### `top`

In the Cygwin terminal, the `top` command is available to monitor system resources. The display will show you CPU usage on the 40 cores in the VM, as well as memory usage. There are many things you can do to customize the display of your `top` window. See the resources [here](https://opensource.com/article/18/8/top-tips-speed-up-computer).

### Windows Task Manager

The Windows Task Manager offers a birds-eye view of system resources being used at any given time, although it is less precise than what is available in Cygwin `top`.  The "performance" tab displays a utilization chart for each processor core and information about total utilization.  The "users" tab displays shares of CPU, RAM and disk-memory occupied by each user at any given time; this tab can be very useful for quickly monitoring your usage of system resources relative to that of other users.

## File transfer

There are two main ways that you can copy files between your computer and the VM. The first is to use the `scp` command. You can refer to your account on the VM as `<EID>@ovrw-econ-p02.la.utexas.edu`.  Note that this is the address for the IO VM.  If you are in a different research field with a separate VM allocation, the address will differ slightly.  If you are not comfortable using `scp` on the command line, you can use a GUI `scp` client like WinSCP. 

The other way to transfer files is within the Remote Desktop Connect application on your local computer. Here is a link to do this on [Mac](https://ticket.summithosting.com/hc/en-us/articles/360041678333-RDP-Adding-Local-Drives-Devices-Mac-OS-X-) and on [Windows](https://www.thesagenext.com/support/access-local-drive-files-from-remote-desktop-session).

*NOTE*: Do NOT use Box Drive or Box.com to transfer or download files to the VM. There have been multiple issues with this in the past. Stick to the ways we described above.

# General Performance Tips

## Loops vs. Vectorization

Avoid for-loops wherever possible. Language compilers (i.e. Julia) can sometimes “unroll” loops and make then run comparably fast to vector operations—see [here](https://en.wikipedia.org/wiki/Loop_unrolling) for more information. For the most part, however, operations expressed as matrix-vector operations will run faster than those expressed using loops. This is due to years of optimization in computation that goes into frameworks like BLAS and LAPACK for linear algebra.  [Here](https://www.pythonlikeyoumeanit.com/Module3_IntroducingNumpy/VectorizedOperations.html) is an article demonstrating the gains of vectorized operations relative to explicit for-loops in python.

"Broadcast" operations are an excellent (the fastest) way to perform mathematical commands on arrays of different shapes, where a for-loop might otherwise be necessary.  These operations exist in most languages optimized for linear algebra, e.g. [python](https://realpython.com/numpy-array-programming/#broadcasting), [julia](https://docs.julialang.org/en/v1/manual/functions/#man-vectorized), [matlab](https://fanwangecon.github.io/M4Econ/amto/array/htmlpdfm/fs_broadcast_expand.html).

## Memory efficiency

Storage on disk is not the same as storage in memory. The number “1.0” in a CSV file takes 3 bytes to represent, but the number 1.0 in your programming language takes 8 bytes to represent. Furthermore, if you parallelize your code (see below) and copy your data to 40 different workers, then your program will take 40 times as much memory. So—just because you have a 10GB CSV file and our VM has 250GB of RAM doesn’t mean that you won’t crash the VM when you start your estimation procedure.  The VM is very susceptible to crashes due to memory overload.

*NOTE*: Even though a process is stalled (e.g. once it has completed), it may still occupy RAM.  Once your program completes, ensure that you close out of your GUI or command-line instance that is holding data in memory, and confirm the memory draw no longer exists using one of the resource monitoring methods described above.

## Parallelization

*How* to parallelize your code will depend on the specific problem that you are solving, as well as the language you are using. We will share some example problems below, and on other pages you can find instructions for specific languages. Here, we want to share at a high level how parallel computation works in a computer.

The VM has a total of 40 cores and each one of these cores can only execute *one* process at a time. While there are many programs running on the VM at once (indeed more than 40!), it is the job of the operating system to schedule each of these programs among the 40 cores and give all of the programs time to execute instructions. 

In order to make use of all of these cores in your program, you must *spawn subprocesses*. You can think of these as “children” of the main process that will be killed when your main process exits. Each of these subprocesses has their *own* memory space, that is, variables that they store, libraries that are loaded, etc. Some languages (Matlab, Python) will automatically load all of the variables and libraries from the main process into the subprocesses when you use parallelization techniques. Other languages (Julia, R) require you to explicitly load the variables and functions that you need in your subprocesses. The trade-off is ease of use vs. memory efficiency: If you use Python and spawn 40 subprocesses, the memory footprint of your program will immediately increase by 40X. You can control this if you use Julia at the expense of having to explicitly state what you want to share between subprocesses.

*NOTE*: Since multiple users share the 40 cores, it is best practice to avoid spawning 40 subprocesses, since all 40 cores would then be used for your parallelized operation.  While the CPU will allocate processes efficiently over cores and time in the event of an overload from multiple users, using all 40 cores may slow down the operations of other users and VM performance overall.  It is also worth noting that generating additional subprocesses requires more overhead operations (communication between subprocesses and the master process), so the incremental gains from using additional cores may not be very large.  A good approach is to begin with a serial (non-parallel) version of your operation, observe the time it takes to run and resources used.  Then incrementally ratchet up the number of cores used, observing runtime and resource-demands in each instance, until you can run your parallelized operation with "sufficient" speed while not hogging too much system resources.  Also beware of packages that automatically run operations in parallel.  You will need to know how to control the resources that these packages utilize, as they may default to use all available cores.

Typically, you want to think about problems that are “embarrassingly parallel.” This means that each subproblem can be run without any dependence on the entire state at once. One good example is computing a likelihood. When sampling is iid, the likelihood of each observation is independent of the likelihood of any other observation. This means that we can send the values for one observation to a subprocess, then compute the likelihood in this subprocess and send the result back to the main process. Another type of embarrassingly parallel problem is bootstrapping: For one resample of your data, you can compute parameter estimates without relying on any of the other bootstrap resamples.

# Pseudo-Random Number Generation (P-RNG)

When we ask a computer to generate a sequence of "random" numbers, it actually generates a sequence of numbers that only approximate randomness because computers are not good at doing anything truly randomly.  Instead, software will algorithmically produce a stream of pseudo-random numbers from a seed state by deterministically updating the seed state in a way that exhibits stochastic properties.  When we draw random numbers in a programming environment, we are either interacting with 1) a global RNG and a seed that is unknown to the user (from system entropy) or a seed defined by the user, or 2) a user-defined RNG with a user-defined seed.  Research often necessitates generating data randomly and that the results must be reproducible.  So in the first place, it is important to understand how your chosen programming language handles pseudo-random number generation and best-practices for ensuring your random sequence consistently approximates a random sequence.  For example, in Python, the best-practice is to avoid using the global RNG and to instead seed a user-defined random number generator, which can be passed to functions.  For example:

```python
from numpy.random import default_rng

rng = default_rng(12345)                 # seed RNG (seed can be any number)
draws = rng.normal(0,1,size=(10,10))     # (10,10) matrix of draws from std. normal
```

If using parallel processing, however, more care is required.  For example, in Python, if one passed the user-defined RNG above to each child process and used it to draw random numbers in the same way on each child process, identical sequences would be drawn.  It is unlikely that this could be the intended outcome because a more efficient approach would have been to draw the random numbers outside of the parallel process and pass the resulting data structure identically to the child processes.

It is more likely that the researcher wants to draw different, independent sequences of random numbers on each child process.  To accomplish this, one should instead spawn a `SeedSequence`, from which children can be spawned.  These children can be used as individual seeds for an individual RNG or treated as their own `SeedSequence` to produce grandchildren, and so on.  From a `SeedSequence`, a researcher should spawn as many child seeds as child processes they plan to use, and then use these seeds to seed an RNG for each child process, then pass these RNGs to the child processes in an iterable (list or tuple in Python).  Having done this, each child process is endowed its own independent RNG and stream of pseudo-random states, all of which is then reproducible from the initial seed of the initial `SeedSequence`.  For example:

```python
from numpy.random import SeedSequence, default_rng

ss = SeedSequence(12345)

# Spawn off 10 child SeedSequences to pass to child processes.
child_seeds = ss.spawn(10)
# Generate a list of RNGs, each seeded by one of the 10 child seeds.
streams = [default_rng(s) for s in child_seeds]

# For convenience, can avoid direct use of SeedSequence,
# instead spawn the same RNGs ('streams') directly from a parent generator.
parent_rng = default_rng(12345)
streams = parent_rng.spawn(10)

# Or use one of the child seeds to produce (4) grandchildren.
grandchildren = streams[0].spawn(4)
```

More information about P-RNG in Python: [link](https://numpy.org/doc/stable/reference/random/generator.html).  More about hazards and best-practices of P-RNG with parallel computing: [link 1](https://numpy.org/doc/stable/reference/random/parallel.html), [link 2](https://blog.scientific-python.org/numpy/numpy-rng/).

Say something about Julia and Matlab?
