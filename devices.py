"""Where each model runs: on an NVIDIA card with room for it, and on the CPU only as the last resort.

The rule is Ephraiem's: use a GPU whenever one is available, and the CPU only when none has room.
A card another program is computing on stays eligible (most machines have one card, shared), but
a model must leave that program a wide margin, BUSY_MARGIN_GB, and an idle card is preferred.
The launcher asks place() once for all the models it is about to start, then starts each model's
server.py with server_env(): a model placed on a card sees only that card, one that must not use a
card (the CPU asked for, or every card full) sees none, and any other (Apple's GPU asked for, or no
NVIDIA card found) gets the launcher's own environment unchanged. A model loaded at 8 or 4 bits is
quantized with bitsandbytes, which is for NVIDIA cards only: the launcher marks it (place's nvidia_only),
and it gets a card with room or NoRoom, never Apple's GPU or the CPU in its place.

The cards are read from `nvidia-smi`, never from torch, so this file needs the standard library
only and the launcher never imports torch (only server.py does). gpus() runs nvidia-smi; place()
calls gpus() unless it is handed the cards; server_env() is pure.

Usage:
    import devices
    for placement in devices.place([4.1, 4.1]):
        print(placement["device"], placement["gpu"], placement["why"])
    env = devices.server_env(placement, os.environ)   # for that model's server.py
    devices.place([5.4], nvidia_only=[True])          # a quantized model: a card with room, or NoRoom

Sizes are in GB of 1e9 bytes, like the launcher's memory estimates; nvidia-smi reports MiB.
"""
import csv
import math
import os
import platform
import subprocess

import oneshot

# ---------------------------------------------------------------- the rule's constants, in one place

# GPU_MARGIN_GB: the room an idle card must keep beyond a model's estimate (launcher.needs_gb). It is for what a
# server holds beyond the estimate's own terms: CUDA's context, measured at 0.11 to 0.15 GB, and memory torch reserves
# without using, at most 0.32 GB; 0.47 GB at most together (IFM/K2-Horizon-3.7B and Qwen/Qwen3.5-4B on an RTX 3060,
# 2026-12-06). It is not room for a longer conversation: that is the estimate's window term (GPU_WINDOW_GB). K2's
# estimate, 11.62 GB, is accurate: its measured peaks are 10.30 GB on a short reply, 11.14 GB after 4,096 reasoning
# tokens, and 12.23 GB with a 7,153-token prompt, past what the window term covers. A margin of 1.0 GB kept it off an
# idle 12 GB card with 12.47 GB free by 0.15 GB.
GPU_MARGIN_GB = 0.5
BUSY_MARGIN_GB = 4.0         # the same on a card another process is computing on: that job may still grow, and
                             # running it out of memory costs its owner more than our slower run costs us
DEVICES = ("auto", "cuda", "mps", "cpu")   # what place() may be asked for; server.py's --device choices
NVIDIA_SMI = "nvidia-smi"
NVIDIA_SMI_TIMEOUT = 10      # seconds; a healthy nvidia-smi answers in well under one
MIB = 2 ** 20                # nvidia-smi's unit for memory
GB = 1e9
VISIBLE = "CUDA_VISIBLE_DEVICES"   # which cards a CUDA program may see, by UUID or index
ORDER = "CUDA_DEVICE_ORDER"        # how CUDA numbers them (for an index); PCI_BUS_ID makes its numbers nvidia-smi's
PCI_ORDER = "PCI_BUS_ID"
CPU_LAST_RESORT = "the CPU, which is slow"


# ---------------------------------------------------------------- the cards

def _nvidia_smi(query):
    """The rows nvidia-smi gives for one --query-... option, as lists of stripped fields; None when
    nvidia-smi is missing, fails, or takes too long."""
    try:
        answer = oneshot.run_captured([NVIDIA_SMI, query, "--format=csv,noheader,nounits"],
                                     text=True, errors="replace", timeout=NVIDIA_SMI_TIMEOUT)   # bad bytes never raise
    except (OSError, subprocess.SubprocessError):
        return None
    if answer.returncode != 0:
        return None
    return [[field.strip() for field in row] for row in csv.reader(answer.stdout.splitlines()) if row]


def _card(row, busy_uuids):
    """One card as gpus() describes it, from a --query-gpu row; None for a row that does not parse
    (garbage, or "[N/A]" memory, which some cards report and which cannot be sized)."""
    try:
        index, uuid, name, free_mib, total_mib = row
        card = {"index": int(index), "name": name, "free_gb": float(free_mib) * MIB / GB,
                "total_gb": float(total_mib) * MIB / GB, "busy": uuid in busy_uuids, "uuid": uuid}
    except ValueError:
        return None
    sizes_ok = math.isfinite(card["total_gb"]) and 0 <= card["free_gb"] <= card["total_gb"]
    if card["index"] < 0 or not uuid or not sizes_ok:
        return None
    return card


def _visible(cards, value):
    """The cards CUDA_VISIBLE_DEVICES leaves to this process, in its order, as CUDA reads it.

    Each entry is a card's index or its UUID (a unique prefix such as GPU-8f3a will do, as CUDA
    allows). As in CUDA, the list stops at the first entry that names no card, a card named twice
    counts once, and an empty value leaves no card. An index is read as nvidia-smi's (PCI bus)
    number, which is CUDA's own only under CUDA_DEVICE_ORDER=PCI_BUS_ID; server_env() always sets
    that for the servers, so a card place() picks is the card its server gets.
    """
    chosen = []
    for entry in (part.strip() for part in value.split(",")):
        if entry.isdecimal():
            match = [card for card in cards if card["index"] == int(entry)]
        elif entry.lower().startswith("gpu-"):
            match = [card for card in cards if card["uuid"].lower().startswith(entry.lower())]
        else:
            match = []
        if len(match) != 1:
            break
        if match[0] not in chosen:
            chosen.append(match[0])
    return chosen


def gpus():
    """The NVIDIA cards this process may use, each {"index", "name", "free_gb", "total_gb", "busy",
    "uuid"}, in nvidia-smi's order. busy means another process is computing on the card (nvidia-smi
    --query-compute-apps). [] when nvidia-smi is missing or fails, or when CUDA_VISIBLE_DEVICES is
    set and empty. When CUDA_VISIBLE_DEVICES is set, only the cards it names are considered (_visible).

    When nvidia-smi lists the cards but not the processes on them, every card reads as idle: busy
    only orders the choice among cards with room, so a wrong "idle" costs a preference, not a crash.
    """
    rows = _nvidia_smi("--query-gpu=index,uuid,name,memory.free,memory.total")
    if not rows:
        return []
    apps = _nvidia_smi("--query-compute-apps=gpu_uuid,pid") or []
    busy_uuids = {row[0] for row in apps if row and row[0]}
    cards, seen = [], set()
    for card in (_card(row, busy_uuids) for row in rows):
        if card and card["index"] not in seen and card["uuid"] not in seen:   # garbage may repeat a row
            seen.update((card["index"], card["uuid"]))
            cards.append(card)
    if VISIBLE in os.environ:
        cards = _visible(cards, os.environ[VISIBLE])
    return cards


# ---------------------------------------------------------------- where each model goes

class NoCudaRoom(ValueError):
    """Keep the usual explicit CUDA error and identify the model that did not fit."""

    def __init__(self, position, reason):
        """Keep the original order's model position for the launcher's diagnostic."""
        super().__init__(f"--device cuda: {reason}")
        self.position = position


class NoRoom(ValueError):
    """A model that may only run on an NVIDIA card (place's nvidia_only: a quantized load, which never falls back
    to Apple's GPU or the CPU) found no card with room. `position` is its place in the call's models, `need` its need
    in GB (None when unknown), `best` the card with the most free memory once the models before it were counted (a
    gpus() card, None when there is none), `free` that card's free GB then, `where` that card as a placement line
    names it ("NVIDIA GeForce RTX 3060 (GPU 1)"), `margin` the room it must keep beyond a model's need (_margin), and
    the message says why in plain words (_no_room's, or the device asked for). The caller names the model and its
    precision, which this file never knows."""

    def __init__(self, position, need, best, free, why):
        super().__init__(why)
        self.position, self.need, self.best, self.free = position, need, best, free
        self.where = _label(best) if best else None
        self.margin = _margin(best) if best else GPU_MARGIN_GB


def _need(value):
    """A model's need in GB, or None when its size is unknown; ValueError for anything else."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"a model's need must be a number of GB (or None when unknown), not {value!r}")
    return float(value)


def _free(card, given):
    """A card's free memory in GB once the models placed before in this call are counted."""
    return card["free_gb"] - given[card["index"]]


def _margin(card):
    """The room a card must keep beyond a model's need: BUSY_MARGIN_GB when another job computes on it."""
    return BUSY_MARGIN_GB if card["busy"] else GPU_MARGIN_GB


def _minimum_free(need, margin):
    """The free GB a card needs for a model of `need` GB: the need plus `margin`, or the margin alone when the need is
    not known (the model's fit is then not checked, as before)."""
    return margin if need is None else need + margin


def _fits(card, given, need):
    """Check available room against the known need and the card's safety margin."""
    return _free(card, given) >= _minimum_free(need, _margin(card))


def _preference(card, given):
    """The order among cards with room: an idle card before a busy one, then the most free memory."""
    return (card["busy"], -_free(card, given))


def _label(card):
    """'NVIDIA GeForce RTX 3060 (GPU 1)'."""
    return f"{card['name']} (GPU {card['index']})"


def _fallback():
    """Where server.py's --device auto goes when no NVIDIA card is used, in plain words."""
    if platform.system() == "Darwin":
        return f"using Apple's GPU if this Mac has one, otherwise {CPU_LAST_RESORT}"
    return f"using {CPU_LAST_RESORT}"


def _on_card(card, given, need):
    """The placement on `card`, saying why (and that the card is shared, when it is)."""
    free = _free(card, given)
    if card["busy"]:
        why = f"{_label(card)}, shared with another job, has {free:.1f} GB free"
        kept = f"{BUSY_MARGIN_GB:.1f} GB kept clear for that job"
        why += f": this model's size is unknown, so it may not fit ({kept})" if need is None else \
            f": enough for the {need:.1f} GB this model needs plus {kept}"
    elif need is None:
        why = f"{_label(card)} has {free:.1f} GB free; this model's size is unknown, so it may not fit"
    else:
        why = f"{_label(card)} has {free:.1f} GB free for the {need:.1f} GB this model needs"
    return {"device": "cuda", "gpu": card["index"], "uuid": card["uuid"], "why": why, "hide_gpus": False,
            "gpu_name": card["name"]}


def no_visible_nvidia():
    """Why a model that may only run on an NVIDIA card has none, in plain words (QP10): "no NVIDIA GPU is visible to
    this launch", with "because CUDA_VISIBLE_DEVICES is set and empty" when it is. It never says the machine has none:
    a card hidden from this launch is not seen here."""
    reason = "no NVIDIA GPU is visible to this launch"
    if os.environ.get(VISIBLE) == "":
        reason += " because CUDA_VISIBLE_DEVICES is set and empty"
    return reason


def _no_room(cards, given, need):
    """Why no card was chosen, in plain words (before the fallback)."""
    if not cards:
        if os.environ.get(VISIBLE) == "":
            return "CUDA_VISIBLE_DEVICES is empty, so no GPU may be used"
        return "no NVIDIA GPU was found"
    wanted = _minimum_free(need, GPU_MARGIN_GB)
    # A shared card that would have had room were it idle: the busy margin alone kept the model off it.
    held = [card for card in cards if card["busy"] and _free(card, given) >= wanted]
    if not held:
        most = max(cards, key=lambda card: _free(card, given))
        return (f"no GPU has {_minimum_free(need, _margin(most)):.1f} GB free "
                f"(the most is {_free(most, given):.1f} GB, "
                f"on {_label(most)}{', shared with another job' if most['busy'] else ''})")
    card = max(held, key=lambda card: _free(card, given))
    model = "" if need is None else f"{need:.1f} GB for this model plus "
    why = (f"{_label(card)} has {_free(card, given):.1f} GB free, but it is shared with another job, so it would "
           f"need {_minimum_free(need, BUSY_MARGIN_GB):.1f} GB ({model}{BUSY_MARGIN_GB:.1f} GB kept clear for that job)")
    idle = [card for card in cards if not card["busy"]]
    if idle:
        most = max(idle, key=lambda card: _free(card, given))
        why = (f"no idle GPU has {wanted:.1f} GB free (the most is {_free(most, given):.1f} GB, on {_label(most)}), "
               f"and {why}")
    return why


def _place_in_order(needs, only, requested, cards, order):
    """One placement per model, the models taken in `order` (their positions in `needs`): the card with room each
    prefers, else the fallback, as place describes; the results stay in the models' own order, and a NoRoom or the
    --device cuda error names the model by its own position."""
    given = {card["index"]: 0.0 for card in cards}
    placements = [None] * len(needs)
    for position in order:
        need, card_only = needs[position], only[position]
        room = [card for card in cards if _fits(card, given, need)]
        if room:
            card = min(room, key=lambda card: _preference(card, given))
            placements[position] = _on_card(card, given, need)
            if need is not None:
                given[card["index"]] += need
            continue
        why = no_visible_nvidia() if card_only and not cards else _no_room(cards, given, need)
        if card_only:
            best = max(cards, key=lambda card: _free(card, given)) if cards else None
            raise NoRoom(position, need, best, _free(best, given) if best else 0.0, why)
        if requested == "cuda":
            raise NoCudaRoom(position, why)
        placements[position] = {"device": "auto", "gpu": None, "uuid": None, "why": f"{why}; {_fallback()}",
                                "hide_gpus": bool(cards)}
    return placements


def place(needs_gb, requested="auto", cards=None, nvidia_only=None):
    """One placement per model, in order: {"device": "cuda"|"auto"|"cpu"|"mps", "gpu": int|None,
    "uuid": str|None, "why": str, "hide_gpus": bool}. A CUDA placement also gives "gpu_name", the
    selected card's name.

    needs_gb are the models' needs in GB (as the launcher estimates them; None for a model of
    unknown size). requested is the user's --device:
      auto  each model goes on a card with room for its need plus a margin (_fits): GPU_MARGIN_GB on
            an idle card, BUSY_MARGIN_GB on a card another job is computing on, counting what the
            models before it in this call were given; among those, an idle card first, then the one
            with the most free memory (_preference). With no such card it gets device "auto", gpu
            None, which lets server.py take Apple's GPU if there is one and the CPU otherwise; then
            hide_gpus is True when NVIDIA cards exist (all full), so server.py cannot pick one anyway,
            and "why" names a shared card that only its margin kept the model off. A model of
            unknown size goes on the preferred card with at least the margin free and is not counted
            against it.
      cuda  the same, but a model with no room is a ValueError saying why.
      cpu, mps  every model gets that device; hide_gpus for the CPU, so its server never touches a card.
    `cards` is gpus()'s answer when the caller already has it (one reading for the whole call).
    `nvidia_only` (one flag per model, all False when not given) marks a model that may only run on an NVIDIA card
    (a quantized load): it is placed as above, but with no card that has room, or with cpu or mps asked for, the
    call tries largest-first once after a failed assignment in the original order. If neither order fits,
    it raises the original NoRoom. An NVIDIA-only model never falls back.
    """
    if requested not in DEVICES:
        raise ValueError(f"the device must be one of {', '.join(DEVICES)}, not {requested!r}")
    needs = [_need(value) for value in needs_gb]
    only = list(nvidia_only or [False] * len(needs))
    if len(only) != len(needs):
        raise ValueError("nvidia_only needs one flag per model")
    if requested in ("cpu", "mps") and any(only):
        raise NoRoom(only.index(True), needs[only.index(True)], None, 0.0, f"--device {requested} was asked for")
    if requested in ("cpu", "mps"):
        return [{"device": requested, "gpu": None, "uuid": None, "why": f"--device {requested} was asked for",
                 "hide_gpus": requested == "cpu"} for _ in needs]
    cards = gpus() if cards is None else cards
    order = range(len(needs))
    try:
        return _place_in_order(needs, only, requested, cards, order)
    except NoRoom as first:
        largest_first = sorted(order, key=lambda position: needs[position]
                               if needs[position] is not None else -math.inf, reverse=True)
        if not cards or largest_first == list(order):
            raise
        try:
            return _place_in_order(needs, only, requested, cards, largest_first)
        except ValueError:
            raise first from None


def server_env(placement, env):
    """The environment for one model's server.py, from `env` (not changed in place).

    A placed card: CUDA_VISIBLE_DEVICES is its UUID, which names that card whatever order CUDA
    numbers the cards in. A placement with no UUID (made by hand) falls back to its index, with
    CUDA_DEVICE_ORDER=PCI_BUS_ID so CUDA numbers the cards as nvidia-smi does. A model that must
    not use a card (hide_gpus: the CPU was asked for, or every card is full): CUDA_VISIBLE_DEVICES
    is empty. Otherwise env is unchanged.
    """
    out = dict(env)
    if placement["device"] == "cuda" and placement.get("uuid"):
        out[VISIBLE] = placement["uuid"]
    elif placement["device"] == "cuda" and placement["gpu"] is not None:
        out.update({VISIBLE: str(placement["gpu"]), ORDER: PCI_ORDER})
    elif placement.get("hide_gpus"):
        out[VISIBLE] = ""
    return out
