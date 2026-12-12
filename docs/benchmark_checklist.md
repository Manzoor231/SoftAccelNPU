# Benchmark checklist

Answer these before a performance number goes into a PR, README or doc. Adapted from pstack's [benchmark-checklist](https://github.com/cursor/plugins/blob/main/pstack/skills/benchmark-checklist/SKILL.md).

1. **Did the work happen?** The output of every timed run is checked against a reference (`measured_bench` does this). A number from code that returns early, waits a fixed time, or writes one vector is not a measurement.
2. **Does it break a physical limit?** Compare with the CPU's peak: cores x clock x FLOP per cycle (32 FP32 FLOP/cycle per core for AVX2 FMA on two ports). Anything above peak measured something else.
3. **Does it reproduce?** At least 5 runs; report the median and range. A gap smaller than the run-to-run spread is no difference.
4. **What limits it?** Name the bottleneck from a profile (`perf stat`, `perf record`, AMD uProf), not from reading code.
5. **Was it tuned and comparable?** Release build, same flags, same shapes and thread count on both sides of a comparison.
6. **Does it matter end to end?** Next to a kernel number, give its share of the full model step it belongs to.
7. **Where did it run?** CPU model, thread count, load (`uptime`), date.
8. **Is the machine steady?** Warm the CPU up before timing (both benchmark programs do). Compare two paths inside one process run, back to back, not across runs. On the 4-vCPU cloud VM used on 2026-12-11, the same INT8 1024³ call took about 9 ms in some processes and 16 ms in others, with no code change, so absolute numbers from that VM are provisional.
9. **Is the baseline as good as the new path?** When one side of a comparison gets an optimization (threaded or vectorized loops, fewer copies), give the other side the same one before reporting a speedup. In round 5 the FP32 training baseline got the same threaded, vectorized update step and the same threading rule as the integer trainer before the two were compared.
10. **Small sizes: is threading helping?** Waking the thread pool cost about 50 µs on the cloud VM (an empty `parallel_for`), as long as about 2M multiply-adds on one core. Below that size, run on one core (`parallel_for_if` in `thread_pool.h`), and say which path a small-size number used.
