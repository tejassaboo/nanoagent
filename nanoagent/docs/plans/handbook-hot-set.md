# A handbook's hot set: sending only the passages decisions rest on

## Why

A plugin whose task is decided by a long policy handbook (a travel policy, say) needs the handbook in
the agent's prompt, and the whole handbook is most of every request. Decisions under one handbook
rest on a small set of passages that recurs from request to request. `harness.policy: hot` learns
that set from the runs a plugin's verifier accepted and then sends only it.

Everything here is off by default. A run config that does not set `harness.policy` sends the same
requests as before.

## What a run sends

`harness.policy` adds one section, `## Company travel policy`, to the end of a plugin agent's system
prompt (`nanoagent plugin agent`; the web host is not switched).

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

1. **Warm-up.** Until `hot_min_decisions` verified decisions have been learned (and while no chunk is
   admitted), the agent gets the whole handbook. Every line starts with its line number, and the
   section asks for one line in the message that calls `submit`, such as `CITED: 120-135, 410-412`,
   naming the lines the decision rests on. The task, its tools and the submit schema are unchanged.
2. **Learning.** After a run whose verdict is valid, the cited line ranges are mapped to chunks. Each
   chunk's fingerprint is added to a count-min sketch of citation counts, and a chunk whose estimate
   reaches `hot_min_count` is added to a Bloom filter. A run with an invalid verdict, no `CITED:` line
   or no usable range teaches nothing.
3. **Hot.** The section is then every chunk the Bloom filter reports, in handbook order, still with
   line numbers. It is the same text for every request until another chunk is admitted, so a provider's
   prompt-prefix cache applies to it.

What the two sketches guarantee (`nanoagent.plugin.sketches`, `nanoagent.plugin.hotset`):

- The count-min sketch never undercounts, so a chunk cited `hot_min_count` times is always admitted.
  It overcounts by at most 0.01 x (citations so far) with probability 0.99.
- The Bloom filter has no false negatives, so an admitted chunk is always sent. It reports a chunk
  that was never admitted with probability about `hot_bloom_p`.
- Both errors only add chunks. `hot_twin: exact` runs an exact counter and an exact set in their
  place; its prompts show what the errors changed.

The state is one JSON file per handbook, named by the handbook's SHA-256, in the directory
`hot_state`. Runs in separate processes may share it: an update holds a file lock and replaces the
file whole. A state belongs to its parameters (`hot_min_count`, `hot_bloom_p`, `hot_min_decisions`,
`hot_twin`, `hot_seed`); opening it with others is an error, so give each arm its own directory.

## Settings

All under `harness` in a `nanoagent plugin agent` run config:

| Field | Default | Meaning |
|---|---|---|
| `policy` | `"off"` | `off`, `full`, `hot` or `hot_random` (quote `"off"`: YAML reads a bare `off` as false, which also means off) |
| `policy_file` | `src/plugin/data/policy.txt` | the handbook, a path inside the plugin folder |
| `hot_state` | none | the directory that keeps what is learned; required by `hot` and `hot_random` |
| `hot_min_count` | `2` | citations before a chunk is admitted (one stray citation admits nothing) |
| `hot_bloom_p` | `0.01` | the Bloom filter's false-positive rate |
| `hot_min_decisions` | `8` | verified decisions to learn from before the hot block is sent |
| `hot_labels` | `cited` | `cited`: the agent names the lines and a valid run teaches the hot set. `external`: the handbook is shown as written, nothing is asked of the agent and the run teaches nothing |
| `hot_twin` | `sketch` | `exact` swaps both sketches for exact structures |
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

`nanoagent plugin agent config=run.yaml home=runs/case-017` then prints one `policy:` line to
`run.log` and stores the same record in `messages.json` under `final_metrics.extra.policy`: the mode
(`full`, `warmup`, `hot` or `random`), the chunks and handbook words sent, the hot chunks, the
decisions learned so far, the parameters and the sketches' sizes, and under `learned` what the run
taught (or why it taught nothing).

## Labels from elsewhere

`nanoagent.plugin.hotset.learn(directory, handbook, ranges, params)` takes line ranges from any
source. An evaluation that holds authored labels (for each case, the handbook lines its answer rests
on) runs with `hot_labels: external` and, after each run whose `verdict.json` is valid, calls `learn`
with that case's ranges and the run's `hot_state` directory and parameters:

```python
from pathlib import Path
from nanoagent.plugin import handbook, hotset

book = handbook.read(Path("plugins/acme-flight-policy"))
hotset.learn(Path("runs/hot-state/hot"), book, [(120, 135), (410, 412)], hotset.HotParams())
```

`hot_random` reads a state and never changes it. Point its `hot_state` at the directory a `hot` arm
(or such a script) fills, with the same parameters, to compare the two at equal size.

## Limits

- A passage no earlier decision cited is not in the hot set; a request that needs one is answered
  without it.
- How accurately an agent cites the lines it used has not been measured. A `CITED:` line that names a
  wide range admits every chunk in it once it is cited `hot_min_count` times.
- Once the hot block is sent, a run's citation teaches only chunks the run was sent, so with cited
  labels the hot set stops growing; external labels are not limited that way.
- The run's provenance graph shows the task's system prompt without the policy section; the section
  follows from the run's `policy` record.
- At the size of one handbook (hundreds of chunks) the exact twin picks the same chunks in a few
  kilobytes. The sketches give memory fixed in advance and one-sided error as decisions and handbooks
  accumulate, not a better selection.
- `learn` counts each call as one decision. Calling it twice for one run counts that run twice.
- The state's lock is `flock`, so learning needs a POSIX system.
