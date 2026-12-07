# A handbook's hot set: sending only the passages decisions rest on

## Why

A plugin whose task is decided by a long policy handbook (a travel policy, say) needs the handbook in
the agent's prompt, and the whole handbook is most of every request. Decisions under one handbook
rest on a small set of passages that recurs from request to request. `harness.policy: hot` learns
that set from the runs a plugin's verifier accepted and then sends only it.

Everything here is off by default. A run config that does not set `harness.policy` sends the same
requests as before. (What a run records has two additions that do not depend on the policy: when
OpenRouter reports what a request was billed, the usage in the run's events and trajectory also holds
`billed_cost_nanousd` and `upstream_cost_nanousd`.)

## What a run sends

`harness.policy` adds one section, headed `## <policy_title>` (default `Policy handbook`; the travel
plugins set `Company travel policy`), to the end of a plugin agent's system prompt (`nanoagent plugin agent`; the web host is not switched).

| `policy` | The section holds |
|---|---|
| `off` (default) | nothing: no section |
| `full` | the plugin's whole handbook |
| `hot` | the whole handbook while warming up, then the hot chunks |
| `hot_random` | the same warm-up, then seeded random chunks of at most the hot chunks' word count |

The handbook is `src/plugin/data/policy.txt` in the plugin folder; `harness.policy_file` names another
path inside it. It is cut into chunks: runs of non-blank lines, cut again at line ends so that none has
more than 200 words (`nanoagent.plugin.handbook`). The rule reads no headings or vocabulary, so a new
handbook needs nothing tuned.

## How the hot set is learned

1. **Warm-up.** Until `hot_min_decisions` verified decisions have been learned (or while no chunk is
   admitted), the agent gets the whole handbook. With `hot_labels: cited` (the default) every line
   starts with its line number (never under `policy: full`, which always sends plain text), and the
   section asks for one line in the message that calls `submit`, such as `CITED: 120-135, 410-412`,
   naming the lines the decision rests on. The task, its tools and the submit schema are unchanged.
   The citation is read from one message only: the one that carries the accepted `submit` call (the
   last whose result was not an error). In it, a line that starts with `CITED:` is read first, in the
   text and then in the reasoning a reasoning model returns beside the call. DeepSeek V4 Flash leaves
   the text empty and often only states the citation inside a sentence of its reasoning ("Let me
   write CITED: 589-604.", "I'll cite 687-718."), so those two forms are read when no line starts
   with the label. Nothing a later message says is read. Ranges may be written `120-135`, `120–135`,
   `120 to 135` or `L120-L135`. A citation equal to the instruction's own example is taken for an echo
   and discarded; a decision that truly rests on exactly those two ranges therefore teaches nothing.
2. **Learning.** After a run whose verdict is valid, the cited line ranges are mapped to chunks. Each
   chunk's fingerprint is added to a count-min sketch of citation counts, and a chunk whose estimate
   reaches `hot_min_count` is added to a Bloom filter. A run with an invalid verdict, no `CITED:` line
   or no usable range teaches nothing. Two caps keep one sweeping citation from filling the hot set:
   a range of more than 60 lines is dropped (the widest ranges in our citation check were about 35
   lines), and a citation that still reaches more than 12 chunks teaches nothing (the average there
   was 3 to 5 chunks). The run's record lists the dropped ranges.
3. **Hot.** The section is then every chunk the Bloom filter reports, in handbook order, still with
   line numbers. It is the same text for every request until another chunk is admitted, so a provider's
   prompt-prefix cache applies to it.

4. **Exploring.** A run's citation teaches only chunks the run was sent, so a hot block alone could
   never grow. With probability `hot_explore` a request past warm-up gets the whole handbook again
   (mode `explore`), and what it cites may be any passage. The coin is a seeded hash of the task
   input: the same request explores in every process and under `hot_random` too, so reruns are
   reproducible.

What the two sketches guarantee (`nanoagent.plugin.sketches`, `nanoagent.plugin.hotset`):

- The count-min sketch never undercounts, so a chunk cited `hot_min_count` times is always admitted.
  It overcounts by at most 0.01 x (citations so far) with probability 0.99.
- The Bloom filter has no false negatives, so an admitted chunk is always sent. It reports a chunk
  that was never admitted with probability about `hot_bloom_p`.
- Both errors only add chunks. `hot_twin: exact` runs an exact counter and an exact set in their
  place; its prompts show what the errors changed.

The state is one JSON file per handbook, `<first 16 hex digits of the handbook's SHA-256>.json`, in the
directory `hot_state`. Runs in separate processes may share it: an update holds a file lock and replaces the
file whole. A state belongs to its parameters (`hot_min_count`, `hot_bloom_p`, `hot_min_decisions`,
`hot_twin`, `hot_seed`); opening it with others is an error. Only those five are bound: two arms that
differ in anything else (`hot_labels`, `hot_explore`, the adaptive settings, the model) would share a
state without complaint, so they must be given separate directories. Give each learning arm, and each repetition, its own directory; the one
reader that should share a directory is `hot_random`, which only reads a `hot` arm's state (below).

## Settings

All under `harness` in a `nanoagent plugin agent` run config:

| Field | Default | Meaning |
|---|---|---|
| `policy` | `"off"` | `off`, `full`, `hot` or `hot_random` (quote `"off"`: YAML reads a bare `off` as false, which also means off) |
| `policy_file` | `src/plugin/data/policy.txt` | the handbook, a path inside the plugin folder |
| `policy_title` | `Policy handbook` | the section's heading; nothing else in the harness names the handbook's domain |
| `hot_state` | none | the directory that keeps what is learned; required by `hot` and `hot_random` |
| `hot_min_count` | by labels | citations before a chunk is admitted: `2` for cited labels (one stray citation admits nothing), `1` for external ones |
| `hot_explore` | by labels | probability that a request past warm-up gets the whole handbook: `0.1` for cited labels, `0` for external ones |
| `hot_bloom_p` | `0.01` | the Bloom filter's false-positive rate |
| `hot_min_decisions` | `8` | verified decisions to learn from before the hot block is sent |
| `hot_labels` | `cited` | `cited`: the agent names the lines and a valid run teaches the hot set. `external`: the handbook is shown as written, nothing is asked of the agent and the run teaches nothing |
| `hot_twin` | `sketch` | `exact` swaps both sketches for exact structures |
| `hot_explore_adapt` | `0` | adaptive exploration, off at `0`: how much of the hot block's excess failure rate is added to `hot_explore` (see below) |
| `hot_explore_max` | `0.5` | the most the adapted rate can reach |
| `hot_adapt_min_runs` | `20` | runs needed of each kind (hot block sent, whole handbook sent) before the rate adapts |
| `hot_seed` | `0` | selects the hash functions and `hot_random`'s order |
| `stop_on_submit` | `false` | end the task at its first accepted submit, with no closing model call (independent of `policy`) |

```yaml
_ > nanoagent.cli.plugin.PluginOpenRouterAgentConfig:
plugin: plugins/acme-flight-policy
task: book-flight
arguments: cases/case-017.json
inputs: []
timeout: 120.0
llm > nanoagent.llm.openrouter.OpenRouterConfig:
  model: deepseek/deepseek-v4-flash
  max_tokens: null
  temperature: 0.0
  max_attempts: 3
  read_timeout: 120.0
  input_price: 0.06
  output_price: 0.18
  extra_body: ['provider={"order": ["nebius/fp8"], "allow_fallbacks": false}']
harness > nanoagent.harness.nanoagent.NanoAgentConfig:
  max_steps: 6
  cost_limit: null
  token_limit: null
  context_window: null
  hooks: []
  skills: null
  context_files: []
  events: null
  stop_on_submit: true
  policy: hot
  hot_state: runs/hot-state/hot
```

## Adaptive exploration

A fixed `hot_explore` spends the same share of whole-handbook requests whether the hot set is
complete or missing passages. With `hot_explore_adapt` (beta) above 0 the rate follows the evidence:

    excess = (f_hot - f_full) - z * sqrt(f_hot (1 - f_hot) / n_hot + f_full (1 - f_full) / n_full)
    eps    = clip(hot_explore + beta * max(0, excess), hot_explore, hot_explore_max)

- `f_hot` is the failure rate of this handbook's recent runs that were sent the hot block (mode `hot`),
  and `n_hot` their count.
- `f_full` and `n_full` are the same for its runs that were sent the whole handbook under this policy
  (modes `warmup` and `explore`).
- A failure is a run whose verdict is not valid, or one that ended without a verdict: no submit, a
  model or tool error, a timeout. An interrupted run is not counted.
- `excess` is a lower confidence bound on the difference, with `z = 1` standard error (one-sided,
  about 84%). Two rates that differ by chance add nothing: 9 failures against 6 in 30 runs each is an
  excess of 0.10 with a bound below 0, so the rate stays at `hot_explore`.
- The counts forget. Each new outcome of a kind first multiplies that kind's counts by 0.98, so they
  weigh about its last 50 runs and never exceed 50. An early hot set that missed passages does not
  keep the rate raised once later hot runs pass.
- Until both kinds have `hot_adapt_min_runs` runs (default 20, as decayed counts: 26 actual runs) the
  rate is `hot_explore`. It never goes below it. A value of 50 or more is refused, since a decayed
  count never gets there.

Why the difference and not `f_hot` alone: the whole handbook fails too (around one run in five in our
smoke test), because the model errs. The raw failure rate would mostly track the model. The excess
failure of the hot block over the whole handbook, on the same handbook and the same stream, is the
part a missing passage can explain, and sending the whole handbook more often is what lets a citation
reach that passage.

What the signal is in practice: validity is the same acceptance signal that already gates learning. In
a benchmark it is the task's verifier; in a deployment it stands for whatever accepts a decision (an
approval, an audit), which may arrive late or not at all. Only "ended without a submit" is observable
by the harness alone. Treat results with adaptation on as depending on that feedback being available.

Mechanics:

- The counters live in the handbook's state file as `outcomes: {"hot": [runs, failures], "full": [runs,
  failures]}` (decayed sums, stored as numbers), updated under the same lock and atomic replace as learning. They are separate from
  `decisions`, which still counts learned decisions only.
- Only `hot` runs write them, with cited and external labels alike, and only when beta is above 0. A
  state no adapting run has touched has no `outcomes` key, and a state without one reads as zeros.
- `hot_random` never writes. It computes the rate from the counters in the state it reads, so given the
  same state and settings it draws the same coin as the `hot` run it is paired with. Run it before
  the paired `hot` run on each request (the `hot` run changes the counters when it ends), or point it
  at a copy taken at that moment.
- With beta above 0 a run's `policy` record has an `exploration` object (`eps0`, `eps`, `adapted`,
  `beta`, `eps_max`, `min_runs`, `z`, `decay`, `excess` (the raw difference), `excess_lcb` (the bound
  the rate used), `hot_runs`, `hot_failures`, `f_hot`, `full_runs`, `full_failures`, `f_full`: the
  values the coin used; the counts are decayed, so not whole numbers) and an `observed` object (what the run then counted); `run.log`
  has a `policy observed:` line, also for a run that ended without a verdict.
- The rate a run uses comes from the counters as they were when it started, read without the lock;
  with several runs on one state at once it can lag by as many outcomes as there are concurrent runs.
  No count is lost.
- The two rates are not measured on the same requests. The coin belongs to the request, so at a fixed
  rate the exploring requests are a fixed subset, and warm-up runs are the stream's first requests. If
  those happen to be easier or harder than the rest, the difference shows up as excess; the bound
  guards against chance, not against that.

When to set it: with cited labels, where the hot set grows only through exploration and a fixed 0.1
can leave it stalled; `hot_explore_adapt: 1.0` adds one point of exploration per point of excess
failure the bound supports. Leave it at 0 for a fixed-rate arm, and whenever no acceptance signal reaches the harness.

## Switching it on and off

The switch is one field, in the run config or on the command line after `--` (slimconfig's
`key=value` overrides), so one config file serves the baseline and every arm:

```sh
nanoagent plugin agent config=run.yaml home=runs/off  -- harness.policy=off     # stock NanoAgent
nanoagent plugin agent config=run.yaml home=runs/full -- harness.policy=full    # the whole handbook
nanoagent plugin agent config=run.yaml home=runs/hot  -- harness.policy=hot harness.hot_state=runs/hot-state/hot
nanoagent plugin agent config=run.yaml home=runs/null -- harness.policy=hot_random harness.hot_state=runs/hot-state/hot
```

To install the fork where it will run (Python 3.12 or later; `uv` or `pip`):

```sh
uv venv --python 3.12 && uv pip install "git+https://github.com/tejassaboo/nanoagent.git@production#subdirectory=nanoagent"
.venv/bin/nanoagent plugin        # prints the plugin commands
```

In three sentences: the harness stores, per handbook, a count-min sketch of how often each passage
was cited by a verified decision and a Bloom filter of the passages cited often enough. It runs where
`nanoagent plugin agent` builds the agent's system prompt (the selection) and after the verifier's
verdict (the learning). It cuts context by sending the passages in the filter in place of the whole
handbook, which is most of every request.

`nanoagent plugin agent config=run.yaml home=runs/case-017` then prints one `policy:` line to
`run.log` and stores the same record in `messages.json` under `final_metrics.extra.policy`: the mode
(`full`, `warmup`, `hot`, `random` or `explore`, with `explored` true or false), the chunks and
handbook words sent, the hot chunks, the
decisions learned so far, the parameters and the sketches' sizes, and under `learned` what the run
taught (or why it taught nothing).

## Labels from elsewhere

`nanoagent.plugin.hotset.learn(directory, handbook, ranges, params)` takes line ranges from any
source. An evaluation that holds authored labels (for each case, the handbook lines its answer rests
on) runs with `hot_labels: external` and, after each run whose `verdict.json` is valid, calls `learn`
with that case's ranges and the run's `hot_state` directory and parameters (for external labels the
harness uses `min_count=1` unless `hot_min_count` is set):

```python
from pathlib import Path
from nanoagent.plugin import handbook, hotset

book = handbook.read(Path("plugins/acme-flight-policy"))
hotset.learn(Path("runs/hot-state/hot"), book, [(120, 135), (410, 412)], hotset.HotParams(min_count=1))
```

`hot_random` reads a state and never changes it. Point its `hot_state` at the directory a `hot` arm
(or such a script) fills, with the same parameters, to compare the two at equal size.

## Limits

- A passage no earlier decision cited is not in the hot set; a request that needs one is answered
  without it.
- Citations are noisy labels. In one check (DeepSeek V4 Flash, two handbooks, 47 runs) every run
  yielded a citation, but only about 45% of the cited chunks were ones the scenario's author marked
  as needed, and about 62% of the needed chunks were cited; a third of the runs named the line only
  in the looser sentence forms. A citation that names a wide range admits every chunk in it once it
  is cited `hot_min_count` times, which is why the cited default is 2.
- With cited labels the hot set grows only through exploring requests, one in ten by default; each
  costs a whole handbook. External labels are not limited that way, and do not explore.
- The exploration coin belongs to the request, not to its arrival: a request that is repeated (a
  benchmark's second pass) explores every time or never. A passage needed only by requests whose coin
  says no is not learned from citations.
- The threshold and the exploration rate were chosen offline on authored labels (ten handbooks):
  external labels with a threshold of 1 sent every needed passage to 73% of requests past warm-up in
  14% of the words on a first pass (55% in 8% with a threshold of 2), and 93% in 16% by a third pass.
- The run's provenance graph shows the task's system prompt without the policy section; the section
  follows from the run's `policy` record.
- At the size of one handbook (hundreds of chunks) the exact twin picks the same chunks in a few
  kilobytes. The sketches give memory fixed in advance and one-sided error as decisions and handbooks
  accumulate, not a better selection.
- `learn` counts each call as one decision. Calling it twice for one run counts that run twice.
- The state's lock is `flock`, so learning needs a POSIX system.

## A rejected submit says what to fix

This is not part of the hot-set policy, and no setting turns it on or off: it holds for every agent
task of every plugin, under `full`, `hot` and `hot_random` alike, so it does not differ between arms.

When a `submit` call does not match the task's output schema, the error the model reads lists every
problem at once, each led by its field's path, in place of the first one only:

```
Error: ValueError: the submit arguments do not match the schema (2 problems). Fix all of them in one call:
- clause: value "60.040" is not allowed. Allowed values: "INTRODUCTION", "DEFINITIONS", …
- legs[0].cabin: missing required field
```

- The lines come only from the task's own output schema (the JSON Schema of its output class in
  `contract.py`, the same one the model is given as `submit`'s parameters), checked with `jsonschema`
  (`nanoagent.plugin.schemacheck`). Nothing in NanoAgent names a plugin, a handbook or a field.
- A line says one of: a value outside a closed list, with the values allowed (the first 80, then
  "… and K more"); a missing field; an unknown field, with the fields there are; a wrong type, with
  the one expected. Lines are sorted by path, so the same call always gets the same text.
- A value the schema accepts is still built into the output class as before, and an error from that
  step reaches the model unchanged.
- Only the text of a rejection changed. A rejected submit is still an error result that submits
  nothing: it does not end a `stop_on_submit` run, and a run with no accepted submit still ends as
  "no submit". An accepted submit returns `Submitted.` and stores the same output as before.
- Runs made before this change gave a model one problem per rejection and no list of allowed values.
  Compare arms only among runs made on the same side of it.

## Comparing arms fairly

- **Baseline.** The same-LLM baseline is `policy: full`: the plain handbook, no line numbers, no citation
  request. A cited `hot` arm pays for line numbers and the citation request while it warms up or explores
  (11-15% more prompt tokens on the first call in the smoke test), so this baseline is the conservative
  one. To isolate selection alone, add "full with citations": `policy: hot`, `hot_labels: cited`,
  `hot_min_decisions` larger than the stream, which never leaves warm-up. Say which baseline a number uses.
- **Same everything else.** Compared arms share the model, provider pin, `stop_on_submit`, `max_steps`
  and `max_tokens`, and each learning arm starts from an empty `hot_state`.
- **Cost.** `final_metrics.extra` in `messages.json` holds `cost` (from the configured token prices) and,
  when OpenRouter reports them, `billed_cost_usd`, `upstream_cost_usd` and `providers`. Most of a long
  stable prompt is billed at the cached rate, so dollar savings are smaller than token savings: report both.
  A run that ends without a verdict (no submit, an error) writes no `messages.json`: take its tokens and
  cost from the `done` event of the events stream (`harness.events`) and its mode from the `policy:` line
  of `run.log`, or its cost is silently missing from the arm's total.
