# Reflections: The Numba RNG Bug

## The Problem

The worm Monte Carlo algorithm was completely broken. On a 32-site honeycomb
lattice, the worm would open (create two defect endpoints), then run for
500,000 steps without ever closing. Only 1 out of 10,000 sweeps produced a
usable sample. The long-range version was even worse: 0 out of 50 sweeps
closed on L=6.

The frustrating part: acceptance rates looked fine (~67%), the PRNG passed
basic statistical tests (mean 0.50, pair correlation 0.01), and the lattice
structure was verified correct by 31 passing tests. Everything looked right,
but nothing worked.

## The Debugging Trail

### First wrong hypothesis: the LR algorithm

I initially assumed the bug was specific to the long-range worm. The LR
version has weighted proposals, Metropolis-Hastings corrections, and a
degree-2 constraint that the simple worm doesn't have. I spent time
scrutinizing the MH acceptance ratio formula, checking whether `W_w / W_z`
was inverted, whether the degree constraint was too aggressive, whether the
alias table was biased.

This was wrong. When I finally tested the *simple* worm on the *short-range*
honeycomb lattice, it was equally broken. Only 1/1000 samples collected.
The bug was in the shared foundation, not the extension.

### Second wrong hypothesis: stale Numba cache

After discovering the simple worm was also broken, I cleared all
`__pycache__` directories and re-ran. Still broken. The cache wasn't the
issue.

### Third wrong hypothesis: RNG state corruption

I thought maybe `worm_sweep_until_eulerian` was corrupting the RNG state.
I tested the PRNG in isolation --- mean, variance, pair correlation all
looked correct. I tested JIT vs Python calls --- identical values. The PRNG
was fine.

### The misleading diagnostic

I wrote a test that pre-computed what random numbers worm_step *should*
consume, then compared against the actual output. The predictions didn't
match the results, so I concluded the RNG was desynchronized. I spent time
chasing that.

The real issue: my "prediction" code used `rng_copy = rng.copy()` and
called `_xorshift_uniform(rng_copy)` three times to preview the values.
But this preview was itself subject to the same Numba bug I hadn't yet
discovered. The preview returned `(correct, 0, 0)`, so my predictions
were wrong, making the comparison useless.

### The breakthrough: tracking defect positions

I stopped trying to predict random numbers and just tracked where the
defects actually went over 2000 steps:

```
Unique du sites: [0, 1]
Unique dv sites: [8, 9, 10, 11, 12, 13, 15]
```

Defect u only ever visited sites 0 and 1. On a lattice where site 0 has
neighbors [1, 25, 7], the defect *never* went to 25 or 7. Over 2000 steps,
with ~333 opportunities to pick each neighbor, the probability of never
picking neighbor 25 is (2/3)^333 --- effectively zero.

This was the smoking gun. The neighbor selection was broken.

### Instrumenting the worm step

I wrote a JIT function that traced every step --- logging the random values
r0 (pick defect), r1 (pick neighbor), r2 (accept/reject), along with the
chosen neighbor k and site z:

```
step  0: pick=V w=14 r1=0.0000 k=0 z=15
step  1: pick=U w= 1 r1=0.0000 k=0 z= 0
step  2: pick=U w= 0 r1=0.0000 k=0 z= 1
...
```

**r1 was always 0.** Every single step, the second random draw returned
zero, so `k = int(0.0 * 3) = 0`, and the worm always picked the first
neighbor. The defect walk was completely deterministic.

### Isolating the Numba bug

Once I knew r1 was always zero, I wrote a minimal reproduction:

```python
@njit
def three_draws(rng):
    r0 = _xorshift_uniform(rng)
    r1 = _xorshift_uniform(rng)
    r2 = _xorshift_uniform(rng)
    return r0, r1, r2
```

Result: `(0.0536, 0.0, 0.0)`. The first call returned correctly, the
second and third returned zero.

But this worked fine:

```python
@njit
def via_loop(rng):
    out = np.empty(3)
    for i in range(3):
        out[i] = _xorshift_uniform(rng)
    return out
```

Result: `[0.0536, 0.9901, 0.6467]`. All three values correct.

The bug is in Numba 0.64's JIT compiler. When a function that mutates an
array argument (`state[0] += ...`) is called multiple times with results
stored in separate local variables, the compiler incorrectly applies common
subexpression elimination. It caches the `state[0]` read from the first
call and reuses it for subsequent calls, ignoring the mutations. The
loop-based version forces the compiler to re-read `state[0]` each
iteration because the array index goes through a loop variable.

I also tested fully inlining the PRNG code (no function call at all) ---
same bug. The issue is the repeated `rng[0]` access pattern, not the
function call boundary.

## The Fix

Added `_draw_randoms(state, out)` that draws N uniform floats into an
array via a loop:

```python
@njit(cache=True)
def _draw_randoms(state, out):
    for i in range(out.shape[0]):
        v = _splitmix_next(state)
        bits = v & np.int64(9007199254740991)
        out[i] = float(bits) * (1.0 / 9007199254740992.0)
```

Updated `worm_step`, `lr_worm_step`, and `_alias_sample` to pre-draw all
random numbers into a small array, then unpack:

```python
_r = np.empty(3)
_draw_randoms(rng_state, _r)
r0, r1, r2 = _r[0], _r[1], _r[2]
```

After the fix: 64/64 tests pass, simple worm collects 1000/1000 samples,
LR worm collects 2000/2000 samples on L=4 and L=10.

## What I'd do differently

1. **Test the simplest case first.** I debugged the LR worm for a long time
   before checking whether the simple worm even worked. Running the simple
   worm on the short-range lattice would have shown the bug immediately.

2. **Track outputs, not inputs.** I spent time trying to predict what
   random numbers worm_step would consume. I should have just logged what
   the function actually did at each step. The `r1=0.0000` pattern in the
   trace was immediately obvious.

3. **Don't trust "it works in isolation."** The PRNG passed every test I
   threw at it --- mean, variance, correlation, JIT-vs-Python consistency.
   The bug only appeared when the function was called multiple times *inside
   another JIT function*. Testing components in isolation is necessary but
   not sufficient; you need integration-level checks too.

4. **Suspect the toolchain.** When the math is right, the logic is right,
   and the tests still fail, the bug might be in the compiler. I should
   have written the minimal `three_draws` reproduction earlier instead of
   re-reading the algorithm code for the fifth time.
