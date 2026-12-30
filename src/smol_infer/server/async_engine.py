"""Drive a generation engine from asyncio."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncGenerator, Callable, Sequence
from functools import partial
from queue import Empty, SimpleQueue
from threading import Thread

from smol_infer.config.sampling_params import SamplingParams
from smol_infer.engine.generation import (
    GenerationEngine,
    RequestState,
    RequestStatus,
)

logger = logging.getLogger(__name__)

type _Outputs = asyncio.Queue[int | Exception]


class RequestRejected(ValueError):
    """The engine can never run this request."""


class AsyncEngine:
    """Run a :class:`GenerationEngine` on its own thread.

    A step blocks until the device finishes, which would stall the event loop. The
    engine is not thread-safe either, so only its thread touches it: coroutines
    queue commands, which run between steps. Tokens return to the event loop in one
    callback per step.
    """

    def __init__(self, engine: GenerationEngine) -> None:
        self._engine = engine
        self._commands: SimpleQueue[Callable[[], None] | None] = SimpleQueue()
        # Only the engine thread uses this.
        self._outputs: dict[str, _Outputs] = {}
        self._thread = Thread(target=self._run, name="engine", daemon=True)

    def start(self) -> None:
        """Start stepping. Must be called on the event loop that will read tokens."""
        self._loop = asyncio.get_running_loop()
        self._thread.start()

    async def stop(self) -> None:
        """Close the engine after its current step."""
        self._commands.put(None)
        # The thread may still need this loop to deliver its last tokens.
        await asyncio.to_thread(self._thread.join)

    async def generate(
        self,
        request_id: str,
        prompt_token_ids: Sequence[int],
        max_new_tokens: int,
        stop_token_ids: frozenset[int],
        sampling: SamplingParams,
    ) -> AsyncGenerator[int]:
        """Yield output tokens, including the stop token that ends them, if any.

        Closing the generator early cancels the request. Raises
        :class:`RequestRejected` before the first token if it cannot run.
        """
        outputs: _Outputs = asyncio.Queue()
        submit = partial(
            self._engine.submit,
            request_id,
            prompt_token_ids,
            max_new_tokens,
            stop_token_ids,
            sampling=sampling,
        )
        self._commands.put(partial(self._submit, request_id, submit, outputs))
        try:
            for _ in range(max_new_tokens):
                output = await outputs.get()
                if isinstance(output, Exception):
                    raise output
                yield output
                if output in stop_token_ids:
                    return
        finally:
            self._commands.put(partial(self._release, request_id))

    def _run(self) -> None:
        engine = self._engine
        while True:
            try:
                # Sleep while there is nothing to generate.
                while command := self._commands.get(block=not engine.has_pending):
                    command()
                engine.close()
                return
            except Empty:
                pass
            try:
                tokens = [
                    (outputs, token.token_id)
                    for token in engine.step()
                    if (outputs := self._outputs.get(token.request_id)) is not None
                ]
            except Exception as error:
                # The batch shares one forward, so there is no single culprit.
                logger.exception("generation step failed")
                self._send([(outputs, error) for outputs in self._outputs.values()])
                for request_id in tuple(self._outputs):
                    self._release(request_id)
            else:
                if tokens:
                    self._send(tokens)

    def _submit(
        self, request_id: str, submit: Callable[[], RequestState], outputs: _Outputs
    ) -> None:
        try:
            state = submit()
        except ValueError as error:
            self._send([(outputs, RequestRejected(str(error)))])
            return
        if state.status == RequestStatus.REJECTED:
            self._send([(outputs, RequestRejected(state.rejection_reason))])
            return
        self._outputs[request_id] = outputs

    def _release(self, request_id: str) -> None:
        """Forget a request, cancelling it if it is still running."""
        self._outputs.pop(request_id, None)
        self._engine.cancel(request_id)

    def _send(self, items: Sequence[tuple[_Outputs, int | Exception]]) -> None:
        self._loop.call_soon_threadsafe(_deliver, items)


def _deliver(items: Sequence[tuple[_Outputs, int | Exception]]) -> None:
    for outputs, item in items:
        outputs.put_nowait(item)
