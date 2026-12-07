"""NanoAgent's in-process agent-loop harness."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from nanoagent.core import workspace
from nanoagent.core.agent import Agent, AgentResult, StopReason
from nanoagent.harness.base import ProgressSink, RunnerCapabilities, RunnerRequest, RunnerResult, RunnerUnavailableError
from nanoagent.inference.providers import MissingKeyError
from nanoagent.runtime.build import build_agent
from nanoagent.runtime.config import AgentConfig, AgentDefinitionConfig
from nanoagent.runtime.model import Model
from omegaconf import MISSING
from slimconfig import Config


@dataclass
class NanoAgentConfig(Config):
    """Configuration owned only by NanoAgent's agent loop."""

    max_steps: int = MISSING
    cost_limit: float | None = MISSING
    token_limit: int | None = MISSING
    context_window: int | None = MISSING
    hooks: list[str] = MISSING
    skills: str | None = MISSING
    context_files: list[str] = MISSING
    events: str | None = MISSING
    # End a plugin agent task at its first accepted submit, instead of asking the model once more for
    # a closing answer (one model call fewer per task). Only `nanoagent plugin agent` reads it.
    stop_on_submit: bool = False
    # The handbook text a plugin agent's system prompt ends with (nanoagent.plugin.policy; the docs
    # are docs/plans/handbook-hot-set.md). "off" adds nothing, "full" the plugin's whole handbook,
    # "hot" the chunks earlier verified runs cited (the whole handbook until enough are learned) and
    # "hot_random" as many words of random chunks, the control. Quote "off" in YAML.
    policy: str = "off"
    # The handbook, a path inside the plugin folder.
    policy_file: str = "src/plugin/data/policy.txt"
    # The heading the handbook section goes under; a plugin's domain names it (e.g. "Company travel policy").
    policy_title: str = "Policy handbook"
    # The fields below are read by "hot" and "hot_random" only (nanoagent.plugin.hotset).
    # The directory that keeps what is learned, one file per handbook; shared by concurrent runs.
    hot_state: str | None = None
    # A chunk is admitted to the hot set once it has been cited this often. Null: 2 for cited labels
    # (one stray citation admits nothing), 1 for external ones.
    hot_min_count: int | None = None
    hot_bloom_p: float = 0.01  # the false-positive rate of the hot set's Bloom filter
    hot_min_decisions: int = 8  # verified decisions to learn from before the hot block is sent
    # Where the lines a decision rests on come from: "cited" (the agent names them, and a valid run
    # teaches the hot set) or "external" (the caller of nanoagent.plugin.hotset.learn supplies them).
    hot_labels: str = "cited"
    # The probability that a request past warm-up is sent the whole handbook, so that its citation
    # can teach a passage outside the hot block; the coin is a seeded hash of the task input.
    # Null: 0.1 for cited labels, 0 for external ones (which reach every passage anyway).
    hot_explore: float | None = None
    # Adaptive exploration (0: off). The rate becomes hot_explore + hot_explore_adapt * (a lower
    # confidence bound of: the failure rate of this handbook's recent runs sent the hot block, minus
    # that of its recent runs sent the whole handbook), kept between hot_explore and hot_explore_max,
    # once both kinds have hot_adapt_min_runs (decayed) runs. A failure is an invalid verdict or a run
    # that ended without one; "hot" runs count theirs in hot_state.
    hot_explore_adapt: float = 0.0
    hot_explore_max: float = 0.5
    hot_adapt_min_runs: int = 20
    hot_twin: str = "sketch"  # or "exact": an exact counter and set in place of the two sketches
    hot_seed: int = 0  # selects the sketches' hash functions and hot_random's order

    def runtime(self, *, system_prompt: str) -> AgentConfig:
        return AgentConfig(
            system_prompt=system_prompt,
            max_steps=self.max_steps,
            cost_limit=self.cost_limit,
            token_limit=self.token_limit,
            context_window=self.context_window,
            hooks=self.hooks,
            skills=self.skills,
            context_files=self.context_files,
            events=self.events,
        )


class AgentFactory(Protocol):
    def __call__(self, instructions: str | None) -> tuple[Agent, str]: ...


class NanoAgentRunner:
    """Run requests through NanoAgent's in-process agent loop."""

    name = "nanoagent"
    capabilities = RunnerCapabilities(
        streaming=True,
        reasoning=True,
        tools=True,
        usage=True,
        cancellation=True,
        history=True,
    )

    def __init__(
        self,
        cfg: AgentDefinitionConfig,
        *,
        agent_factory: AgentFactory | None = None,
    ) -> None:
        self._cfg = cfg
        # Built on the first run, like a PI profile's credentials are only needed when it runs.
        self._model: Model | None = None
        self._factory = agent_factory or self._configured_agent

    def _configured_agent(self, instructions: str | None) -> tuple[Agent, str]:
        clean = instructions.strip() if instructions else ""
        suffix = f"Application instructions:\n{clean}" if clean else None
        if self._model is None:
            try:
                self._model = Model.from_config(self._cfg.model)
            except MissingKeyError as error:
                raise RunnerUnavailableError(str(error)) from None
        agent = build_agent(self._cfg, model=self._model, prompt_suffix=suffix)
        return agent, agent.system_prompt

    async def run(self, request: RunnerRequest, emit: ProgressSink) -> RunnerResult:
        agent, system_prompt = self._factory(request.instructions)
        transcript = [
            {"role": "system", "content": system_prompt},
            *[dict(message) for message in request.messages],
        ]
        emitted_tools = 0
        terminal_snapshot: AgentResult | None = None

        def on_delta(kind: str, text: str) -> None:
            emit({"type": "delta", "kind": kind, "text": text})

        def on_step(result: AgentResult) -> None:
            nonlocal emitted_tools, terminal_snapshot
            for row in result.tool_calls[emitted_tools:]:
                emit({"type": "tool", **row})
            emitted_tools = len(result.tool_calls)
            if result.stop_reason is StopReason.RUNNING:
                emit(
                    {
                        "type": "step",
                        "step": result.steps,
                        "usage": result.usage,
                        "cost": result.cost,
                        "metrics": (
                            result.profile.steps[-1].to_dict()
                            if result.profile is not None and result.profile.steps
                            else None
                        ),
                    }
                )
            else:
                terminal_snapshot = result

        try:
            if request.workspace is None:
                result = await agent.run(
                    request.input,
                    messages=transcript,
                    on_delta=on_delta,
                    on_step=on_step,
                    on_tool=emit,
                )
            else:
                with workspace.use(request.workspace):
                    result = await agent.run(
                        request.input,
                        messages=transcript,
                        on_delta=on_delta,
                        on_step=on_step,
                        on_tool=emit,
                    )
        except Exception:
            if terminal_snapshot is None:
                raise
            result = terminal_snapshot
        return RunnerResult.from_agent_result(result)

    def forget_model(self) -> Model | None:
        """Drop the model the first run built, so the next builds one with the credentials set now.

        Runs in flight may still use it, so the caller closes it later.
        """
        model, self._model = self._model, None
        return model

    async def aclose(self) -> None:
        if self._model is not None:
            await self._model.aclose()

    def availability(self) -> tuple[bool, str | None]:
        return True, None

    @property
    def definition(self) -> AgentDefinitionConfig:
        """Resolved NanoAgent definition, including profile model overrides."""
        return self._cfg


NanoAgentHarness = NanoAgentRunner

__all__ = ["AgentFactory", "NanoAgentConfig", "NanoAgentHarness", "NanoAgentRunner"]
