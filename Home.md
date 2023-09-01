# Benchmarks
> ## [Rust](/nateybear/parallel-racers/wiki/Rust)

# How to use Makefile

## 1. Set Environment

We will set the `MACHINE` environment variable to differentiate benchmark tests run on different machines.

- Mac/Linux: `export MACHINE="nate-m2"`
- Windows CMD Prompt: `set MACHINE="eco-vm"`
- Windows Powershell: `$env:MACHINE = "eco-vm"`

## 2. Make target
After setting the `MACHINE`, type `make rust`. This will look in the Makefile for the `rust` target and run those benchmarks.

## Adding new commands to Makefile
Make sure the make target depends on the `MACHINE` environment variable
Example: `rust_output_$(MACHINE)_julia.png`

Add your Makefile rule according to the example, then add your target to one of the bigger phony targets (i.e. rust).
