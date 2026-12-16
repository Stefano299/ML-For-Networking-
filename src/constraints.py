import numpy as np

# Section 3.3 (and the trigger of 4.1): which of the 36 features an attacker can change, and in which direction.
# Full reasoning in docs/SECTION3_CONTROLLABLE_FEATURES.md. Section 3.3 uses the client with
# feature_directions(["fwd"], ["pad", "delay", "set"]) (no extra packets, 12 features).
#
# The attacker acts only on the packets it sends ("fwd" = client -> server/proxy, "bwd" = server/proxy -> client)
# and can only (project specification, Section 3.3):
#   pad    - add bytes to the payload of its data packets (bytes are never removed)
#   inject - send extra packets, empty or with payload, at any time of the flow (packets are never removed)
#   delay  - send a packet (and the ones after it) later (never earlier)
#   set    - choose a value of its own TCP stack: the window of its first packet
# It cannot change the protocol, the destination port, the TCP flags or the TCP options (the specification's
# "immutable headers"), so those features are not in CONTROLLABLE.
#
# For every controllable feature: the operations that move it up and the ones that move it down. An operation is
# "<operation>_<direction of the packets>"; "a+b" means that both are needed. log1p and Min-Max are increasing
# functions, so a direction of the raw feature is the same direction of the scaled feature the model sees.
CONTROLLABLE = {
    # Payload sizes (CICFlowMeter counts the payload bytes of each packet)
    "Fwd.Packet.Length.Max": {"up": ["pad_fwd", "inject_fwd"], "down": []},
    "Fwd.Packet.Length.Mean": {"up": ["pad_fwd", "inject_fwd"], "down": ["inject_fwd"]},  # down: small packets
    # Min up would need padding every packet, also the empty ones (SYN, pure ACKs), which carry no payload
    "Fwd.Packet.Length.Min": {"up": [], "down": ["inject_fwd"]},
    "Bwd.Packet.Length.Max": {"up": ["pad_bwd", "inject_bwd"], "down": []},
    "Bwd.Packet.Length.Min": {"up": [], "down": ["inject_bwd"]},
    "Min.Packet.Length": {"up": [], "down": ["inject_fwd", "inject_bwd"]},
    # Counts: every injected packet adds its TCP header (20-60 bytes); act_data_pkt_fwd counts fwd packets with payload
    "Fwd.Header.Length": {"up": ["inject_fwd"], "down": []},
    "Bwd.Header.Length": {"up": ["inject_bwd"], "down": []},
    "act_data_pkt_fwd": {"up": ["inject_fwd"], "down": []},
    "Down.Up.Ratio": {"up": ["inject_bwd"], "down": ["inject_fwd"]},  # = floor(bwd packets / fwd packets)
    # Rates: bytes or packets divided by the flow duration; a late packet or a delay makes the flow longer
    "Flow.Bytes.s": {"up": ["pad_fwd", "inject_fwd", "pad_bwd", "inject_bwd"],
                     "down": ["delay_fwd", "inject_fwd", "delay_bwd", "inject_bwd"]},
    "Bwd.Packets.s": {"up": ["inject_bwd"], "down": ["delay_fwd", "inject_fwd", "delay_bwd"]},
    # Times between packets of one direction: a delay makes a gap longer, an injected packet splits a gap
    "Fwd.IAT.Max": {"up": ["delay_fwd", "inject_fwd"], "down": ["inject_fwd"]},
    "Fwd.IAT.Min": {"up": ["delay_fwd", "inject_fwd"], "down": ["inject_fwd"]},
    "Bwd.IAT.Max": {"up": ["delay_bwd", "inject_bwd"], "down": ["inject_bwd"]},
    "Bwd.IAT.Min": {"up": ["delay_bwd", "inject_bwd"], "down": ["inject_bwd"]},
    # Times between packets of the whole flow. When one side pauses the other usually waits (a request, an ACK),
    # so a pause of one side is a gap of the flow. The smallest gap can be between packets of either side, so
    # making it longer needs both sides
    "Flow.IAT.Max": {"up": ["delay_fwd", "delay_bwd"], "down": ["inject_fwd", "inject_bwd"]},
    "Flow.IAT.Min": {"up": ["delay_fwd+delay_bwd"], "down": ["inject_fwd", "inject_bwd"]},
    "Flow.IAT.Std": {"up": ["delay_fwd", "delay_bwd"], "down": ["inject_fwd", "inject_bwd"]},
    # Active / idle periods (idle = a gap longer than 5 s): a long pause creates or extends an idle period and
    # splits an active one, packets sent during a pause remove it
    "Idle.Max": {"up": ["delay_fwd", "delay_bwd"], "down": ["inject_fwd", "inject_bwd"]},
    "Active.Min": {"up": ["delay_fwd", "inject_fwd", "delay_bwd", "inject_bwd"],
                   "down": ["delay_fwd", "inject_fwd", "delay_bwd", "inject_bwd"]},
    "Active.Std": {"up": ["delay_fwd", "inject_fwd", "delay_bwd", "inject_bwd"],
                   "down": ["delay_fwd", "inject_fwd", "delay_bwd", "inject_bwd"]},
    # TCP window of the first packet of each direction: chosen by the sender's TCP stack (receive buffer)
    "Init_Win_bytes_forward": {"up": ["set_fwd"], "down": ["set_fwd"]},
    "Init_Win_bytes_backward": {"up": ["set_bwd"], "down": ["set_bwd"]},  # not on proxy flows, see below
}

# The two attackers compared in Section 3.3
ATTACKERS = {
    "client": ["fwd"],                 # main case: the user's device, it controls only what it sends
    "client_server": ["fwd", "bwd"],   # the client and the server together (e.g. the app and its servers)
}
OPERATIONS = ["pad", "inject", "delay", "set"]


def feature_directions(sides, operations=OPERATIONS):
    # {feature: +1 (only up), -1 (only down), 0 (both)} for the features the attacker can change with the given
    # sides ("fwd", "bwd") and operations. The features not in the result are fixed
    available = {f"{op}_{side}" for op in operations for side in sides}

    def possible(alternatives):
        return any(all(part in available for part in alt.split("+")) for alt in alternatives)

    directions = {}
    for feature, moves in CONTROLLABLE.items():
        up, down = possible(moves["up"]), possible(moves["down"])
        if up or down:
            directions[feature] = 0 if (up and down) else (1 if up else -1)
    return directions


def feasible_bounds(X_scaled, feature_names, directions):
    # Bounds of each value of the scaled flows X_scaled (n x 36): the adversarial flow must stay in [lo, hi].
    # Fixed feature: lo = hi = x. Only up: [x, 1]. Only down: [0, x]. Both: [0, 1].
    # Clipping x_adv into [lo, hi] keeps every change in a valid direction; it never increases |x_adv - x|, so an
    # adversarial flow inside the L2 ball of radius eps stays inside it.
    X = np.asarray(X_scaled, dtype=float)
    names = list(feature_names)
    lo, hi = X.copy(), X.copy()
    for feature, d in directions.items():
        j = names.index(feature)
        if d >= 0:
            hi[:, j] = 1.0
        if d <= 0:
            lo[:, j] = 0.0
    # On flows through the proxy (port 3128) the backward packets are sent by the proxy: the server's padding and
    # timing reach the client through it, but the TCP window of the backward packets is the proxy's
    if "Init_Win_bytes_backward" in directions:
        j = names.index("Init_Win_bytes_backward")
        proxy = X[:, names.index("Destination.Port_3128")] == 1
        lo[proxy, j] = hi[proxy, j] = X[proxy, j]
    return lo, hi


def attack_mask(lo, hi):
    # 0/1 mask of the values that can change (same shape as the flows), for the `mask` argument of ART's attacks
    return (hi > lo).astype(np.float32)
