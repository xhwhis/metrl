# tests

End-to-end and chaos tests drive real `metrl-server` and `metrl-worker` processes
through the Tinker SDK.

- Default engine is `mock`. `test_mlx.py` runs the RL loop and sampling flows on the
  MLX engine with a tiny Qwen3 (`just test-mlx`, macOS and macOS CI). `gpu/` runs
  disaggregated (`test_disaggregated.py`) and SPMD multi-GPU (`test_spmd.py`, which also
  drives `engines/megatron/tests/{test_qsa,test_spmd}.py`) Megatron trainer + SGLang
  sampler E2E on real NVIDIA GPUs (`just test-gpu`, Linux CUDA). The default `just test`
  run excludes them.
- Each test gets its own Postgres database cloned from a template, and its own
  object store prefix.
- A test that sets the `servers` fixture above 1 runs that many servers behind
  `tests/balancer.py`, which sends each request to the next server, so state one
  server keeps to itself shows up as a failure.
- Chaos uses `fail` points in Rust (`failpoints` feature) and `METRL_MOCK_FAULT` in the
  mock engine. Assert on recovered results, not on logs. Randomized tests take the
  `seed` fixture; a failure's report prints `METRL_TEST_SEED`, which repeats the run.
- `just test` builds `metrl-server` and `metrl-py` with `--features failpoints`; a test
  turns fail points on by setting `FAILPOINTS` (`name=action;…`) for a process it
  spawns, through `server_env` or `worker_extra_env` for the cluster's own, and checks
  that the fault took effect, so a build without the feature fails instead of passing
  without the fault.
- Multi-tenant flows must interleave at least two orgs and match isolated runs.
- `bench.py` holds the scenario benchmarks, functions named `bench_*` on the same
  fixtures; `pytest` does not collect it, and `just bench` runs it on release builds
  through `scripts/bench.py`. Size a scenario to about 300ms, and change its size only
  together with the numbers in ARCHITECTURE's Operations.
- Add a test for a user-visible behavior or a real failure mode. Do not add tests for
  coverage or to restate an implementation.
