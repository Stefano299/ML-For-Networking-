# Section 3.3 — Which features the attacker can change, and in which direction

> Proposal of 2026-12-12, to confirm with the professor on Tuesday 2026-12-15 (questions at the end).
> Code: `src/constraints.py` (`CONTROLLABLE`, `feature_directions`, `feasible_bounds`, `attack_mask`).
> Used by 3.3 (constrained attacks) and by 4.1 (the backdoor trigger must be in a controllable feature).

## The rule

The specification (3.3) allows the attacker to change a flow only in ways a real sender can produce:
bytes are never removed (padding only), packets are never removed, packets are never sent earlier (only delayed),
and the protocol, ports and fixed header fields stay the same. We apply these rules to the **packets** and derive
what they do to each of our 36 **features**, because most of our features are not totals but statistics over the
packets (max, min, mean, std, rates, ratios). The Section 1 selection removed the totals (`Total.Length.of.*`,
`Total.*.Packets`, `Flow.Duration`, `*.IAT.Total`) because they are almost copies of the features we kept.

The attacker has four operations, each on the packets it sends:

| Operation | What it does | Example |
| --- | --- | --- |
| `pad`    | adds bytes to the payload of a data packet | TLS record padding |
| `inject` | sends an extra packet, empty or with payload, at any time of the flow | dummy packets, keep-alives |
| `delay`  | sends a packet (and the ones after it) later | pausing between requests |
| `set`    | chooses the TCP window of its first packet | socket receive buffer size |

Some statistics can move both ways with these operations. Examples: padding raises the mean packet size, while
an injected small packet lowers it; a delay makes the longest gap longer, while a packet injected inside that
gap splits it. The specification's Δ ≥ 0 holds for every packet (no byte, packet or time is taken away), not
for every statistic.

The scaling is log1p + Min-Max, and both are increasing functions, so "up" in the raw feature is "up" in the
scaled value the model sees. A change of 0.1 in the scaled value is a large change in the raw value. For
`Init_Win_bytes_forward` (raw range 0–65535) it multiplies (1 + window) by about 3.

## Who the attacker is

- **`client` (main case).** The YouTube user, or a tool on their device, wants their flows not to be detected.
  It controls only what the client sends: the forward direction (client → server or proxy). It cannot change what
  Google's servers or the campus proxy (port 3128, half of the YouTube flows) send. This is the strictest
  realistic attacker. The example trigger the specification gives for 4.1 (`Init_Win_bytes_forward`) is also a
  client-side feature.
- **`client_server` (comparison).** The client and the server together (e.g. the app and its own servers). It
  adds the backward direction. On proxy flows the backward packets are sent by the proxy: the server's padding
  and timing still reach the client through it, but the TCP window is the proxy's, so `Init_Win_bytes_backward`
  stays fixed on those flows.

## The 36 features

`+` = can only go up, `−` = can only go down, `±` = both, `fixed` = cannot change.

| Feature | What it is | `client` | `client_server` | How |
| --- | --- | --- | --- | --- |
| `Fwd.Packet.Length.Max` | largest fwd payload | + | + | pad, or inject a bigger packet; bytes can't be removed |
| `Fwd.Packet.Length.Mean` | mean fwd payload | ± | ± | + pad; − inject small/empty packets |
| `Fwd.Packet.Length.Min` | smallest fwd payload | − | − | − inject an empty packet. + would need padding every packet, also the empty SYN and pure ACKs (0 for 79% of YouTube flows) |
| `Bwd.Packet.Length.Max` | largest bwd payload | fixed | + | as the fwd one, done by the server |
| `Bwd.Packet.Length.Min` | smallest bwd payload | fixed | − | as the fwd one |
| `Min.Packet.Length` | smallest payload, both directions | − | − | inject an empty packet (0 for 86% of YouTube flows) |
| `Fwd.Header.Length` | sum of the fwd TCP headers | + | + | every injected packet adds 20–60 bytes |
| `Bwd.Header.Length` | sum of the bwd TCP headers | fixed | + | as above, by the server |
| `act_data_pkt_fwd` | fwd packets with payload | + | + | inject data packets |
| `Down.Up.Ratio` | ⌊bwd packets / fwd packets⌋ (checked on the data) | − | ± | − inject fwd packets; + inject bwd packets |
| `Flow.Bytes.s` | payload bytes / duration | ± | ± | + pad or inject; − delay or a late packet (longer flow) |
| `Bwd.Packets.s` | bwd packets / duration | − | ± | − the client makes the flow longer; + only the server can add bwd packets |
| `Fwd.IAT.Max` | longest gap between fwd packets | ± | ± | + delay; − inject a packet inside the gap |
| `Fwd.IAT.Min` | shortest gap between fwd packets | ± | ± | + delay the packet after it; − inject a packet right after another |
| `Bwd.IAT.Max` / `Bwd.IAT.Min` | gaps between bwd packets | fixed | ± | as the fwd ones, by the server |
| `Flow.IAT.Max` | longest gap of the flow | ± | ± | + a pause of the client (the server waits for its requests and ACKs); − inject a packet inside the gap |
| `Flow.IAT.Min` | shortest gap of the flow | − | ± | − inject a packet right after another; + the shortest gap can be between server packets, so only with both sides |
| `Flow.IAT.Std` | spread of the gaps | ± | ± | + one long pause; − packets that fill the gaps |
| `Idle.Max` | longest idle period (gap > 5 s) | ± | ± | + a pause longer than 5 s; − keep-alive packets during the pause |
| `Active.Min` / `Active.Std` | length of the active periods | ± | ± | pauses split active periods, injected packets extend or join them |
| `Init_Win_bytes_forward` | TCP window of the first fwd packet | ± | ± | set by the client's TCP stack (values 14600, 8192, 5840, 65535 = OS defaults) |
| `Init_Win_bytes_backward` | TCP window of the first bwd packet | fixed | ± (not on proxy flows) | set by the server's TCP stack; on proxy flows it is the proxy's |
| `Fwd.PSH.Flags`, `FIN/RST/ACK/URG.Flag.Count` | TCP flags (0/1 in this dataset) | fixed | fixed | fixed flags (specification). In this dataset they are 0/1 indicators written by CICFlowMeter, not real counts (flows with ACK = 1 have a median of 2 fwd packets), so the attacker does not choose them |
| `min_seg_size_forward` | smallest fwd TCP header (20 or 32) | fixed | fixed | depends on the TCP options agreed by both sides in the handshake |
| `Protocol_17` | UDP | fixed | fixed | protocol type |
| `Destination.Port_*` | service port (one-hot) | fixed | fixed | the port is the service or the proxy; a partial one-hot value is not a flow |
| `Init_Win_bytes_backward_missing` | the server never answered (or UDP) | fixed | fixed | structural |

Totals: **`client` 18 controllable features** (3 only up, 5 only down, 10 both ways), **`client_server` 24**.

Without injection (only `pad`, `delay`, `set`, if the professor does not allow extra packets) the client keeps
12 features: the statistics that injection would lower become "only up" (mean size, IAT max/min/std,
`Idle.Max`). The count features (`Fwd.Header.Length`, `act_data_pkt_fwd`, `Down.Up.Ratio`) and the minimum
sizes become fixed. `feature_directions(["fwd"], ["pad", "delay", "set"])` gives this variant.

## What the feature-space attack ignores

These are the limits of any attack on the features instead of the packets; they are written in the report.

- **Couplings.** One real operation moves several features together. One injected packet raises
  `Fwd.Header.Length`, lowers the mean size and changes the IATs. The attack moves each feature on its own. Every
  change is possible in its direction, but the combination might not match one real flow.
- **Consistency between features.** E.g. `Fwd.Packet.Length.Mean` ≤ `Max` is not enforced. It could be checked
  after the attack by mapping back to raw values with the scaler.
- **Integer values.** `Down.Up.Ratio`, header lengths and packet counts are integers in raw units, the attack
  gives continuous values.
- **Flow timeouts.** A pause longer than CICFlowMeter's flow timeout (120 s) would split the flow in two. The
  scaled values are clipped to [0, 1], i.e. to the range of the training set, and the longest gap there is 120 s.
- **Cost for the attacker.** Padding and dummy packets cost bandwidth, delays and a small TCP window cost speed.
  The L2 budget ε is what limits all of this.

## Check on the saved MLP (`results/models/mlp_youtube`, test set)

L2 PGD (50 steps, step 2.5 ε / 50) on the 31,493 YouTube test flows the model detects (recall 0.918). The
constrained runs keep every step inside the bounds of `feasible_bounds`. The unconstrained run matches ART's
`ProjectedGradientDescent` (evasion 1.000 at ε = 0.5 in both). Evasion rate = share of these flows predicted 0:

| ε | unconstrained | `client`, mask only | `client`, mask + directions | `client`, no injection | `client_server` |
| --- | --- | --- | --- | --- | --- |
| 0.05 | 0.605 | 0.383 | 0.290 | 0.216 | 0.406 |
| 0.1  | 0.937 | 0.766 | 0.632 | 0.501 | 0.792 |
| 0.2  | 0.999 | 0.977 | 0.927 | 0.842 | 0.975 |
| 0.5  | 1.000 | 1.000 | 0.998 | 0.986 | 1.000 |

("mask only" = the 18 client features free in both directions, the others fixed.)

- At small ε the constraints matter. At ε = 0.1 the client evades 63% of the flows against 94% without
  constraints. Of that drop, the mask accounts for 17 points and the directions for 13 more. Above ε ≈ 0.5 the
  detector is evaded anyway: the MLP is not robust, which motivates 3.4.
- The **unconstrained** attack relies on changes that are not possible. Its largest changes are on the ports
  (`Destination.Port_80` +0.13, `_Other` +0.10, partial one-hot values), `Init_Win_bytes_backward`, and
  `act_data_pkt_fwd` −0.07 (removing data packets).
- **What the `client` attack actually changes** (ε = 0.5, mean |change| in scaled units, share of flows moved up / down):

| Feature | mean \|Δ\| | up | down | in practice |
| --- | --- | --- | --- | --- |
| `Fwd.Packet.Length.Mean` | 0.164 | 38% | 58% | mostly smaller mean: small dummy packets |
| `Flow.IAT.Max` | 0.131 | 27% | 73% | mostly shorter: packets inside the longest gap |
| `Init_Win_bytes_forward` | 0.126 | 29% | 70% | mostly a smaller client window |
| `Flow.Bytes.s` | 0.119 | 46% | 52% | both |
| `Bwd.Packets.s` | 0.100 | — | 82% | longer flow |
| `Active.Min` | 0.089 | 52% | 13% | longer active periods |
| `Fwd.IAT.Max` | 0.080 | 55% | 37% | both |
| `Fwd.Packet.Length.Max` | 0.074 | 67% | — | padding |

  The model wants different directions on different flows. For most features the gradient asks for "up" on
  40–60% of the flows, so a one-direction feature helps the attacker only on part of them. The minimum sizes,
  `Flow.IAT.Min` and `Down.Up.Ratio` barely move: they are already 0 on most flows, or the attack needs them to
  go up.

## Questions for the professor (2026-12-15)

1. **Attacker:** only the client (forward direction), or client and server? We propose the client as the main
   case and client + server as a comparison.
2. **Packet injection:** is sending extra packets allowed? If yes, statistics such as the mean packet size or the
   longest gap can also decrease (a dummy packet splits a gap), even if no byte, packet or time is taken away. If
   not, we use the "no injection" variant, where those features can only go up.
3. **TCP initial window:** `Init_Win_bytes_forward` is set by the client's TCP stack, so we treat it as
   controllable in both directions. The specification uses it as an example trigger in 4.1. Is that right, or is it
   an "immutable header"?
4. **Couplings:** is it fine to perturb each feature on its own, as long as each change is in a valid
   direction (and to write the limits above in the report)?

## Code

```python
from src.constraints import ATTACKERS, attack_mask, feasible_bounds, feature_directions

directions = feature_directions(ATTACKERS["client"])          # {feature: +1 / -1 / 0}, the others are fixed
lo, hi = feasible_bounds(X_test_scaled, feature_names, directions)
mask = attack_mask(lo, hi)                                    # per flow, for ART's generate(x, mask=mask)
x_adv = np.clip(x_adv, lo, hi)                                # only valid directions; |x_adv - x| does not grow
```

ART's `mask` only selects the features: it does not know the directions. Clipping into `[lo, hi]` only at the end
gives a feasible flow, but a weaker attack, because the steps were computed without the bounds. Clipping after
every step (what the check above does) is stronger. With ART this is done by clipping in
`_apply_perturbation` of `ProjectedGradientDescentNumpy`, or with a short PGD loop in PyTorch.
