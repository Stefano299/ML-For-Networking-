# Section 3.3 — Which features the attacker can change, and in which direction

> Decided on 2026-12-16: the attacker is the client and it can only pad and delay its packets (no extra packets).
> Code: `src/constraints.py` (`CONTROLLABLE`, `feature_directions`, `feasible_bounds`, `attack_mask`).
> Used by 3.3 (constrained attacks) and by Section 4 (the 4.1 trigger and the features used by the 4.2 clustering).

## What the specification asks

The project text (`docs/project/project-instructions.pdf`, Section 3.3) says that the unconstrained attacks can
produce flows that cannot exist, "e.g., changing the destination port, or reducing the packet size". We have to
find the features an attacker can really control and in which direction, with two examples: the packet size can be
increased by padding, the inter-arrival time can be increased by delaying packets. Then we repeat the ART attacks
changing only those features and only in the allowed direction, using the `mask` parameter and clipping the result.

## Who the attacker is

The attacker is the **client**: the YouTube user, or a tool on their device, who wants their flows not to be
detected. It controls only the packets it sends (forward direction, client → server or proxy). It can't change what
Google's servers or the campus proxy send, so every backward feature is fixed. An attacker that also controls the
server isn't realistic for YouTube, so we don't use it.

## What the attacker can do

We follow the two examples of the specification. The client has three operations, all on its own packets:

| Operation | What it does | Example |
| --- | --- | --- |
| `pad`   | adds bytes to the payload of a data packet | TLS record padding |
| `delay` | sends a packet (and the ones after it) later | pausing between requests |
| `set`   | chooses the TCP window of its first packet | socket receive buffer size |

It can't remove bytes or packets, it can't send a packet earlier, and it doesn't send extra packets. Extra packets
would let some statistics go down (an empty packet lowers the mean packet size, a packet inside the longest gap
splits it), but that is a "reduced packet size" in the features the model sees, which is the specification's example
of what can't happen. So sizes and times can only go up.

The scaling is log1p + Min-Max, and both are increasing functions, so "up" in the raw feature is "up" in the scaled
value the model sees.

## The 36 features

12 features can change: 7 only up, 1 only down, 4 both ways. The other 24 are fixed.

### Can change

| Feature | What it is | Direction | How |
| --- | --- | --- | --- |
| `Fwd.Packet.Length.Max` | largest fwd payload | up | padding |
| `Fwd.Packet.Length.Mean` | mean fwd payload | up | padding |
| `Flow.Bytes.s` | payload bytes / duration | both | up with padding; down with a delay, which makes the flow longer |
| `Bwd.Packets.s` | bwd packets / duration | down | a delay makes the flow longer with the same bwd packets |
| `Fwd.IAT.Max` | longest gap between fwd packets | up | delay the packet after the gap |
| `Fwd.IAT.Min` | shortest gap between fwd packets | up | delay the packet after the gap |
| `Flow.IAT.Max` | longest gap of the flow | up | a pause of the client: the server waits for its requests and ACKs |
| `Flow.IAT.Std` | spread of the gaps | up | one long pause |
| `Idle.Max` | longest idle period (gap > 5 s) | up | a pause longer than 5 s |
| `Active.Min` | shortest active period | both | a pause splits an active period (shorter); delays inside it stretch it (longer) |
| `Active.Std` | spread of the active periods | both | same as `Active.Min` |
| `Init_Win_bytes_forward` | TCP window of the first fwd packet | both | set by the client's TCP stack (values 14600, 8192, 5840, 65535 = OS defaults); the specification calls it a "controllable feature" in 4.1 |

### Fixed

| Feature | Why |
| --- | --- |
| `Fwd.Packet.Length.Min`, `Min.Packet.Length` | going down needs a smaller packet; going up needs padding on every packet, also the SYN and the pure ACKs, which are made by the TCP stack and carry no data (0 for 79% / 86% of the YouTube flows) |
| `Fwd.Header.Length`, `act_data_pkt_fwd` | they count packets: padding makes packets bigger but doesn't add any |
| `Down.Up.Ratio` | ⌊bwd packets / fwd packets⌋: the client would need extra fwd packets |
| `Flow.IAT.Min` | the shortest gap of the flow can be between two server packets, which the client can't delay |
| `Bwd.Packet.Length.Max`, `Bwd.Packet.Length.Min`, `Bwd.Header.Length`, `Bwd.IAT.Max`, `Bwd.IAT.Min`, `Init_Win_bytes_backward` | sent by the server or the proxy |
| `Fwd.PSH.Flags`, `FIN.Flag.Count`, `RST.Flag.Count`, `ACK.Flag.Count`, `URG.Flag.Count` | TCP flags. In this dataset they are 0/1 indicators written by CICFlowMeter, not real counts, so the attacker doesn't choose them |
| `min_seg_size_forward` | smallest fwd TCP header (20 or 32): it depends on the TCP options agreed by both sides in the handshake |
| `Protocol_17` | protocol type |
| `Destination.Port_3128`, `Destination.Port_443`, `Destination.Port_80`, `Destination.Port_Other` | the port is the service or the proxy (the specification's example); a partial one-hot value is not a flow |
| `Init_Win_bytes_backward_missing` | the server never answered (or UDP): structural |

The bounds are computed flow by flow (`feasible_bounds`): an "up" feature of a flow with value x can move in [x, 1],
a "down" feature in [0, x], a "both" feature in [0, 1], a fixed one stays at x. So a feature already at 1 can't go
up on that flow, and `attack_mask` gives 0 there.

## What the feature-space attack ignores

These are the limits of any attack on the features instead of the packets. They go in the report.

- **The server's reaction.** When the client delays a request, the server's answer also comes later, so the backward
  times change too. We keep them fixed, so the adversarial flow can differ a bit from the real one in the backward
  features.
- **Couplings.** One real operation moves several features together (a delay changes `Fwd.IAT.Max`, `Flow.IAT.Max`,
  `Flow.Bytes.s` and `Bwd.Packets.s` at the same time). The attack moves each feature on its own: every change is
  in a possible direction, but the combination might not match one real flow.
- **Consistency between features.** E.g. `Fwd.Packet.Length.Mean` ≤ `Max` is not enforced.
- **Flow timeout.** A pause longer than CICFlowMeter's flow timeout (120 s) would split the flow in two. The scaled
  values are clipped to [0, 1], i.e. to the range of the training set, where the longest gap is 120 s.
- **Cost for the attacker.** Padding costs bandwidth, delays and a small TCP window cost speed. The L2 budget ε is
  what limits all of this.

## Section 4

- **4.1:** the trigger is in `Init_Win_bytes_forward`, which the client controls (the specification uses it as the
  example trigger).
- **4.2:** the clustering uses the 18 features that the client can't change even if it could also send extra
  packets (`features_not_controlled` in `04_backdoor.ipynb`, i.e. the features not in `feature_directions(["fwd"])`).
  All of them are also in the 24 fixed features above, so 4.2 doesn't need to be rerun.

## Code

```python
from src.constraints import attack_mask, feasible_bounds, feature_directions

directions = feature_directions(["fwd"], ["pad", "delay", "set"])   # {feature: +1 / -1 / 0}, the others are fixed
lo, hi = feasible_bounds(X_test_s, FEATURES, directions)
mask = attack_mask(lo, hi)                                          # per flow, for ART's generate(x, mask=mask)
x_adv = attack.generate(X_test_s, mask=mask)
x_adv = np.clip(x_adv, lo, hi)                                      # only valid directions
```

As the specification suggests, ART's `mask` selects the features and the clip at the end removes the changes in the
wrong direction. Clipping never makes |x_adv − x| larger, so the adversarial flow stays inside the L2 ball of radius
ε. The attack is a bit weaker than one that clips after every step, because the steps are computed without the
directions.
