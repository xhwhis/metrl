from typing import Protocol

from metrl._core import Adapter, Context, SampleOptions, SampleResponse, SamplingParams


class Sampler(Protocol):
    """Samples one request at a time; batching across requests is the
    engine's own. Methods follow the Tinker `SamplingClient`.

    Raise `ValueError` for a request that cannot run as given.

    Cache loaded adapters by `Adapter.key`, and let requests that arrive while
    an adapter loads wait for that load instead of starting another: after a
    save, many samples of the new adapter arrive at once.

    `ctx` traces the call: wrap each of its phases, such as loading an adapter
    and computing, in `with ctx.span(name):`. Check `ctx.is_cancelled()`
    between decode steps to stop promptly when a server cancels the sample.
    """

    def has_adapter(self, key: str) -> bool:
        """Whether `key` is already loaded in this sampler's cache.
        Must be fast and thread-safe to call without touching the event loop;
        the worker checks it before taking a gate place so misses download
        outside the gate."""
        ...

    async def sample(
        self,
        ctx: Context,
        model_id: str,
        base_model: str,
        adapter: Adapter | None,
        prompt: list[int],
        num_samples: int,
        sampling_params: SamplingParams,
        options: SampleOptions,
    ) -> SampleResponse:
        """Returns `num_samples` sequences of at most `sampling_params.max_tokens`
        tokens each, sampled on `base_model` with `adapter` applied when it is
        set. `model_id` is the sampling session. `options` selects prompt
        logprobs (full or last N), top-k prompt/sample logprobs, target prompt
        token logprobs, and prompt alternative token draws."""
        ...
