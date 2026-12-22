# Exact conformance checking with repeated labels and silent transitions

A log shows **labels** (`A`), but Sp3llsWizard writes its Declare constraints over **transition
IDs** (`t1`, `t2`). When two transitions share a label, each event can mean either of them, so a
trace has many possible interpretations. These methods find the interpretations with the fewest
constraint violations, and return **all** of them when several tie.

```text
labels:  B   A   E          A -> {t1, t2}
         tB  t1  tE         cost 0   <- returned
         tB  t2  tE         cost 1
```

A log also never shows **silent transitions** (τ), although the net needs them. `silent.py`
guesses where they happened:

```text
net: tA -> tau -> tB       log: A B
     tA  tB                cost 1   (tB needs tau first)
     tA  tau  tB           cost 0   <- returned
```

Cost = number of violated constraint instances (`End`, `Atmost1`, `AlternatePrecedence`).

## Methods

The four methods for repeated labels return the same result as `brute_force.py`: the minimum cost, every optimal
interpretation (in brute-force order) and their violation messages.

| File | Idea | Work for k ambiguous events |
|---|---|---|
| `brute_force.py` | replay every interpretation separately (the reference) | 2^k full replays |
| `incremental.py` | read the trace once, split a world only at a repeated label | 2^k worlds, shared beginnings |
| `branch_and_bound.py` | stop a world once it is already worse than the best answer | often far fewer worlds |
| `state_merging.py` | merge worlds that reach the same constraint state | grows with the number of states, not 2^k |

For silent transitions:

| File | Idea |
|---|---|
| `silent.py` | state merging, plus a shortest-path search over states inside each gap between two events: any number of silent steps, at no cost |

`silent.py` returns the exact minimum cost and every optimal interpretation in which the silent
steps between two events never visit the same constraint state twice. Such a detour can only
add cost, and a silent loop would otherwise give infinitely many tied answers. The tests compare
it with a brute force that tries every silent sequence up to a fixed length.

`declare.py` holds what they share: the three templates, the cost of one interpretation, and
the input checks.

Example: on a 42-event trace with 14 ambiguous events, brute force took about 1 s and state
merging about 1.4 ms.

## Usage

Export the specification with transition IDs (`--symbols ids`). The label map is read from the
same PNML file:

```python
import json
from conformance.exact import state_merging
from conformance.exact.declare import build_constraints, read_pnml

transitions_map, silent_ids = read_pnml("conformance/wnsample/sketch/FIG1.pnml")
spec = json.load(open("conformance/wnsample/sketch/FIG1.json"))
spec["transitionsMap"] = transitions_map
constraints = build_constraints(spec, strict_ids=True)

cost, interpretations, messages = state_merging.align_trace(["A", "B", "B", "D"], transitions_map, constraints)
# cost 1, five tied interpretations
```

- `strict_ids=True` refuses constraints written with labels, because a repeated label would
  merge the transitions that must be kept apart.
- A label that is not in the model raises `UnknownLabelError`.

With silent transitions, pass the silent IDs from the same PNML:

```python
from conformance.exact import silent
cost, interpretations, messages = silent.align_trace(trace, transitions_map, silent_ids, constraints)
```

## Tests

From the repository root (pytest is not in `environment.yml`: `pip install pytest`):

```bash
python -m pytest conformance/exact
```
