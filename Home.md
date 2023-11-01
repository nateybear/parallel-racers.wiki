# Welcome

## Managing VM

### Terminals

There are multiple terminals available on the VM. If you are a Windows user that is used to CMD prompt or Powershell, those are available. If you are a Unix user that is more comfortable with bash, this is available via the Cygwin terminal.

### `top`

In the Cygwin terminal, the `top` command is available to monitor system resources. The display will show you CPU usage on the 40 cores in the VM, as well as memory usage. There are many things you can do to customize the display of your `top` window. See the resources [here](https://opensource.com/article/18/8/top-tips-speed-up-computer).

### File transfer

There are two main ways that you can copy files between your computer and the VM. The first is to use the `scp` command. You can refer to your account on the VM as `<EID>@ovrw-econ-p02.la.utexas.edu`. If you are not comfortable using `scp` on the command line, you can use a GUI `scp` client like WinSCP. 

The other way to transfer files is within the Remote Desktop Connect application on your local computer. Edit your connection settings, then click “add folders”… PLACEHOLDER

## General Performance Tips

### Loops vs. Vectorization

Avoid for loops wherever possible. Language compilers (i.e. Julia) can sometimes “unroll” loops and make then run comparably fast to vector operations—see [here](https://en.wikipedia.org/wiki/Loop_unrolling) for more information. For the most part, however, operations expressed as matrix-vector operations will run faster than those expressed using loops. This is due to years of optimization in computation that goes into frameworks like BLAS and LAPACK for linear algebra.

### Memory efficiency

Storage on disk is not the same as storage in memory. The number “1.0” in a CSV file takes 3 bytes to represent, but the number 1.0 in your programming language takes 8 bytes to represent. Furthermore, if you parallelize your code (see below) and copy your data to 40 different workers, then your program will take 40 times as much memory. So—just because you have a 10GB CSV file and our VM has 250GB of RAM doesn’t mean that you won’t crash the VM when you start your estimation procedure.

### Parallelization

*How* to parallelize your code will depend on the specific problem that you are solving, as well as the language you are using. We will share some example problems below, and on other pages you can find instructions for specific languages. Here, we want to share at a high level how parallel computation works in a computer.

The VM is comprised of 40 cores, or 40 CPUs. Each CPU can execute *one* instruction at a time. While there are many programs running on the VM at once (indeed more than 40!), it is the job of the operating system to schedule each of these programs among the 40 cores and give all of the programs time to execute instructions. 

In order to make use of all of these cores in your program, you must *spawn subprocesses*. You can think of these as “slaves” of the main process that will be killed when your main process exits. Each of these subprocesses has their *own* memory space, that is, variables that they store, libraries that are loaded, etc. Some languages (Matlab, Python) will automatically load all of the variables and libraries from the main process into the subprocesses when you use parallelization techniques. Other languages (Julia, R) require you to explicitly load the variables and functions that you need in your subprocesses. The trade-off is ease-of—use vs memory efficiency: If you use Python and spawn 40 subprocesses, the memory footprint of your program will immediately increase by 40X. You can control this if you use Julia at the expense of having to explicitly state what you want to share between subprocesses.

Typically, you want to think about problems that are “embarrassingly parallel.” This means that each subproblem can be run without any dependence on the entire state at once. One good example is computing a likelihood. When sampling is iid, the likelihood of each observation is independent of the likelihood of any other observation. This means that we can send the values for one observation to a subprocess, then compute the likelihood in this subprocess and send the result back to the main process. Another type of embarrassingly parallel problem is bootstrapping: For one resample of your data, you can compute parameter estimates without relying on any of the other bootstrap resamples.

## Example Parallel Problems

### Rust

### Multinomial Choice