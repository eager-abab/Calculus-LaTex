"""Reproduce Section 7 from the project directory with Python 3 and NumPy."""
from pathlib import Path
from math import comb, sqrt, pi
import numpy as np

rng = np.random.Generator(np.random.PCG64(2026))
N = 100_000
x = np.zeros(N, dtype=np.int32)
out = Path(__file__).resolve().parent / "figures"
points = [(0, 0)]
with (out / "walk-results.tex").open("w") as rows:
    for n in range(1, 257):
        x += 2 * rng.integers(2, size=N, dtype=np.int32) - 1
        if n % 16 == 0:
            points.append((n, np.mean(x*x)))
        if n not in (4, 16, 64, 256):
            continue
        counts = np.bincount((x+n)//2, minlength=n+1)
        assert counts.sum() == N
        z = (2*np.arange(n+1)-n)/sqrt(n)
        density = counts * sqrt(n)/(2*N)
        if n in (4, 64):
            np.savetxt(out / f"walk-{n}.dat", np.column_stack([z,density]), fmt="%.8f")
        exact = comb(n,n//2)/2**n
        approx = 2/sqrt(2*pi*n)
        msd = np.mean(x*x)
        se = np.std(x*x, ddof=1)/sqrt(N)
        print(n, msd, msd/n, se)
        print(f"{n} & {counts[n//2]/N:.5f} & {exact:.5f} & {approx:.5f} & {msd:.3f} & {se:.3f}", r"\\", file=rows)

np.savetxt(out / "walk-msd.dat", points, fmt="%d %.6f")
