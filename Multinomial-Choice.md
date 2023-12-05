We implement a simulated multinomial choice problem to test the multithreading capabilities of the VM, utilizing vectorized operations and just-in-time compilation at times and depending on language.

# Assumptions

100,000 consumers, each with scalar individual characteristic $W$.

10 product choices, each with scalar product characteristic $X$.

1,000 simulation draws $S$ for each consumer-choice, representing the random part of utility.

Then for parameters $\beta = (\beta_0, \beta_1, \beta_2)$, the mean utility for the $i$-th consumer and the $j$-th product and the $s$-th simulant is:

$U_{ijs} = \beta_0 + (\beta_1 + \beta_2 W_i + \beta_3 S_s) X_j$

We simulate data along the three dimensions, generate a vector of fake consumer choices, and assume fixed parameter values.  Then we measure the time it takes to compute conditional choice probabilities for each consumer-choice pair, integrating-out simulants, as well as the total log-likelihood given the fake choices.

# python

most numpy functions 