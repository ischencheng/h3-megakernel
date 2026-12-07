"""SM scheduling for the H3 megakernel.

DAG_Node through tensorize_instructions are from Hazy Research's Megakernels (megakernels/scheduler.py, MIT, see
include/LICENSE); we changed assign_to_sms, serialize_and_pad and tensorize_instructions for our 16-int instructions
and counter slots. SimState, simulate_assign, assign_slots, wait_names, signal_names, set_queues and set_instructions
are ours.
"""

import os

import heapq
from dataclasses import dataclass, field, replace

import torch

from instructions import (
    BaseGlobals,
    Instruction,
    NoOp,
)

LAYER_STEP_WORD = 9  # step << 16 | DiT block: an instruction's step, its block set by dit_block.build_layers; words 0-8 are the op's
WAIT2_SLOT_WORD = 10  # words 10-11: a second slot to wait on and its count, 0 for none; must match h3.cuh
SIGNAL_SLOT2_WORD = 12  # a second signal slot, 0 for none; must match h3.cuh
SIGNAL_SLOT_WORD = 13  # words 13-15 hold signal slot, wait slot, wait count; must match h3.cuh
INTS_PER_INSTRUCTION = 16 # must match config.cuh
TIMING_SLOTS = int(os.environ.get("H3MK_TIMING_STORE_WIDTH", "48"))  # timing slots stored per instruction; config.cuh's TIMING_STORE_WIDTH, set by build.py


@dataclass
class DAG_Node:
    def __hash__(self):
        return hash(tuple(self.instruction.serialize()))

    instruction: Instruction
    dependencies: list["DAG_Node"]

    children: set["DAG_Node"] = field(default_factory=set)
    start_time: float = float("inf")
    end_time: float = float("inf")
    remaining_dependencies: set["DAG_Node"] = field(default_factory=set)
    priority: float = 0

    def earliest_ready_time(self, globs: BaseGlobals):
        if len(self.dependencies) == 0:
            return 0

        return max(dep.end_time for dep in self.dependencies)

    def register_with_parents(self):
        for dep in self.dependencies:
            dep.children.add(self)

    def calc_priority(self, globs: BaseGlobals):
        cur_cost = self.priority
        for dep in self.dependencies:
            pri = cur_cost + dep.instruction.cost(globs)
            dep.priority = max(pri, dep.priority)
            dep.calc_priority(globs)


@dataclass
class Schedule:
    globs: BaseGlobals
    dag_nodes: list[DAG_Node]
    end_node: DAG_Node

    def get_linear_instructions(self):
        # NOTE: assumes this is in topological order
        return [node.instruction for node in self.dag_nodes]

    def smart_assign_to_sms(self):
        return assign_dag_to_sms(self)

    def round_robin_assign_to_sms(self):
        instructions = self.get_linear_instructions()
        return round_robin_assign_to_sms(instructions, self.globs.sm_count())


class ScheduleBuilder:
    @classmethod
    def make_globals(cls, model):
        raise NotImplementedError

    @classmethod
    def make_dag(
        cls, globs, stop_after_op: str | None = None, layer_limit: int | None = None
    ):
        raise NotImplementedError

    @classmethod
    def build(
        cls,
        model,
        stop_after_op: str | None = None,
        layer_limit: int | None = None,
    ):
        globs = cls.make_globals(model)
        dag_nodes, end_node = cls.make_dag(globs, stop_after_op, layer_limit)
        return Schedule(globs, dag_nodes, end_node)

    @classmethod
    def with_new_globals(cls, schedule: Schedule, model):
        return replace(schedule, globs=cls.make_globals(model))


def assign_dag_to_sms(schedule: Schedule) -> list[list[Instruction]]:
    nodes = schedule.dag_nodes
    globs = schedule.globs

    for node in nodes:
        node.register_with_parents()

    for node in nodes:
        node.remaining_dependencies = set(node.dependencies)

    # schedule.end_node.calc_priority(globs)

    sm_count = globs.sm_count()
    sm_queues = [[] for _ in range(sm_count)]

    sm_heap: list[tuple[float, int]] = [(0, i) for i in range(sm_count)]
    heapq.heapify(sm_heap)

    ready_nodes = [n for n in nodes if len(n.dependencies) == 0]

    idx_to_node = {i: n for i, n in enumerate(nodes)}
    node_to_idx = {n: i for i, n in enumerate(nodes)}

    ready_heap = []
    for node in ready_nodes:
        idx = node_to_idx[node]
        # max cost first
        ready_heap.append((-node.instruction.cost(globs), idx))

    heapq.heapify(ready_heap)

    while ready_heap:
        ready_time, idx = heapq.heappop(ready_heap)
        node = idx_to_node[idx]

        sm_time, sm_idx = heapq.heappop(sm_heap)

        start_time = sm_time

        end_time = start_time + node.instruction.cost(globs)

        node.start_time = start_time
        node.end_time = end_time

        sm_queues[sm_idx].append(node.instruction)

        heapq.heappush(sm_heap, (end_time, sm_idx))

        for child in node.children:
            child.remaining_dependencies.remove(node)
            if len(child.remaining_dependencies) == 0:
                idx = node_to_idx[child]
                heapq.heappush(ready_heap, (-child.instruction.cost(globs), idx))

    return sm_queues


def round_robin_assign_to_sms(
    instructions: list[Instruction], sm_count: int
) -> list[list[Instruction]]:
    sm_queues = [[] for _ in range(sm_count)]
    for i, instruction in enumerate(instructions):
        sm_queues[i % sm_count].append(instruction)

    return sm_queues


def zig_zag_assign_to_sms(
    instructions: list[Instruction], sm_count: int
) -> list[list[Instruction]]:
    sm_queues = [[] for _ in range(sm_count)]
    for i, instruction in enumerate(instructions):
        base_id = i % (sm_count * 2)
        if base_id < sm_count:
            sm_queues[base_id].append(instruction)
        else:
            sm_queues[sm_count - 1 - (base_id - sm_count)].append(instruction)

    return sm_queues


def collect_into_waves(instructions: list[Instruction]):
    waves: list[list[Instruction]] = []
    cur = []
    for instruction in instructions:
        if cur == [] or cur[-1].opcode() == instruction.opcode():
            cur.append(instruction)
        else:
            waves.append(cur)
            cur = [instruction]

    if len(cur) > 0:
        waves.append(cur)

    return waves


def wave_assign_to_sms(
    schedule: Schedule,
) -> list[list[Instruction]]:
    instructions = schedule.get_linear_instructions()
    globs = schedule.globs
    sm_count = globs.sm_count()

    waves = collect_into_waves(instructions)

    sm_queues = [[] for _ in range(sm_count)]

    sm_heap: list[tuple[float, int]] = [(0, i) for i in range(sm_count)]
    heapq.heapify(sm_heap)

    for wave in waves:
        sorted_by_biggest_cost = sorted(wave, key=lambda x: x.cost(globs), reverse=True)

        for ins in sorted_by_biggest_cost:
            sm_cost, sm_idx = heapq.heappop(sm_heap)
            sm_cost += ins.cost(globs)
            heapq.heappush(sm_heap, (sm_cost, sm_idx))
            sm_queues[sm_idx].append(ins)

    return sm_queues


def pool_assign_to_sms(
    instructions: list[Instruction], sm_count: int, memory_fraction: float
) -> list[list[Instruction]]:
    memory_instructions = []
    compute_instructions = []

    for ins in instructions:
        pool = ins.tags()["pool"]
        match pool:
            case "memory":
                memory_instructions.append(ins)
            case "compute":
                compute_instructions.append(ins)
            case _:
                raise ValueError(f"Unknown pool: {pool}")

    mem_sms = round(sm_count * memory_fraction)
    compute_sms = sm_count - mem_sms

    memory_queues = round_robin_assign_to_sms(memory_instructions, mem_sms)
    compute_queues = round_robin_assign_to_sms(compute_instructions, compute_sms)

    return memory_queues + compute_queues


@dataclass
class SimState:
    """when each SM is free and each slot complete at the end of a simulated schedule, in cost units"""
    sm_free: list[float]
    slot_time: dict


def simulate_assign(instructions: list[Instruction], sm_count: int, cost, start: SimState | None = None,
                    slot_ready: dict | None = None):
    """list scheduling on modeled SMs: a free SM takes the ready instruction with the longest path to the end;
    instructions in dependency order, so the queues follow one topological order and cannot deadlock"""
    n = len(instructions)
    costs = [float(cost(ins)) for ins in instructions]
    signals = [signal_names(ins) for ins in instructions]
    waits = [wait_names(ins) for ins in instructions]
    known = dict(slot_ready or {})
    left, waiters = {}, {}
    for i in range(n):
        for name in signals[i]:
            left[name] = left.get(name, 0) + 1
    for i in range(n):
        for name in waits[i]:
            if name in left:
                waiters.setdefault(name, []).append(i)
            else:
                assert name in known, f"{instructions[i]} waits on {name}, which nothing signals"

    # longest path to the end, through the slots
    slot_bl, prio = {}, [0.0] * n
    for i in range(n - 1, -1, -1):
        prio[i] = costs[i] + max((slot_bl.get(name, 0.0) for name in signals[i]), default=0.0)
        for name in waits[i]:
            slot_bl[name] = max(slot_bl.get(name, 0.0), prio[i])

    pending = [sum(name in left for name in waits[i]) for i in range(n)]
    ready = [max((known[name] for name in waits[i] if name in known), default=0.0) for i in range(n)]
    slot_time = {}
    released = [(ready[i], -prio[i], i) for i in range(n) if pending[i] == 0]  # inputs complete at ready[i]
    heapq.heapify(released)
    avail = []  # inputs complete by now: (-prio, index)
    sm_free = list(start.sm_free) if start is not None else [0.0] * sm_count
    sm_heap = [(t, s) for s, t in enumerate(sm_free)]
    heapq.heapify(sm_heap)
    queues = [[] for _ in range(sm_count)]
    for _ in range(n):
        t, s = heapq.heappop(sm_heap)
        while released and released[0][0] <= t:
            r, p, i = heapq.heappop(released)
            heapq.heappush(avail, (p, i))
        if not avail:  # this SM idles until the next instruction's inputs are complete
            r, p, i = heapq.heappop(released)
            t = r
            heapq.heappush(avail, (p, i))
            while released and released[0][0] <= t:
                r, p, i = heapq.heappop(released)
                heapq.heappush(avail, (p, i))
        _, i = heapq.heappop(avail)
        end = max(t, ready[i]) + costs[i]
        queues[s].append(instructions[i])
        heapq.heappush(sm_heap, (end, s))
        for name in signals[i]:
            slot_time[name] = max(slot_time.get(name, 0.0), end)
            left[name] -= 1
            if left[name] == 0:
                for w in waiters.get(name, ()):
                    ready[w] = max(ready[w], slot_time[name])
                    pending[w] -= 1
                    if pending[w] == 0:
                        heapq.heappush(released, (ready[w], -prio[w], w))
    assert all(v == 0 for v in left.values()), "some instructions never became ready"
    sm_end = [0.0] * sm_count
    for t, s in sm_heap:
        sm_end[s] = t
    return queues, SimState(sm_end, slot_time)


def assign_to_sms(
    mode: str,
    schedule: Schedule | None = None,
    instructions: list[Instruction] | None = None,
    sm_count: int | None = None,
    memory_fraction: float | None = None,
    cost=None,
):
    """cost(ins): runtime for mode "sim" (simulate_assign)"""
    if schedule is not None:
        instructions = schedule.get_linear_instructions()
        sm_count = schedule.globs.sm_count()
    assert instructions is not None and sm_count is not None, "pass a schedule, or instructions and sm_count"

    match mode:
        case "rr":
            return round_robin_assign_to_sms(instructions, sm_count)
        case "zz":
            return zig_zag_assign_to_sms(instructions, sm_count)
        case "wave":
            assert schedule is not None, "wave mode needs a schedule"
            return wave_assign_to_sms(schedule)
        case "sim":
            assert cost is not None, "sim mode needs cost(ins)"
            return simulate_assign(instructions, sm_count, cost)[0]
        case "dag":
            assert schedule is not None, "dag mode needs a schedule"
            return assign_dag_to_sms(schedule)
        case "pool":
            assert memory_fraction is not None
            return pool_assign_to_sms(
                instructions, sm_count, memory_fraction=memory_fraction
            )
        case _:
            raise ValueError(f"Unknown mode: {mode}")


def assign_slots(instructions: list[Instruction]):
    """Barrier slot id and number of signaling instructions per slot name; id 0 means no slot"""
    slots, counts = {}, {}
    for ins in instructions:
        for name in signal_names(ins):
            slots.setdefault(name, len(slots) + 1)
            counts[name] = counts.get(name, 0) + 1
    for ins in instructions:
        for name in wait_names(ins):
            assert name in slots, f"{ins} waits on {name}, which nothing signals"
    return slots, counts


def wait_names(ins: Instruction) -> list:
    """The slot names an instruction waits on: ins.wait, then ins.wait2"""
    return [name for name in (ins.wait, ins.wait2) if name is not None]


def signal_names(ins: Instruction) -> list:
    """The slot names an instruction signals: ins.signal is one name, or a list of up to two"""
    if ins.signal is None:
        return []
    names = ins.signal if isinstance(ins.signal, list) else [ins.signal]
    assert len(names) <= 2, f"{ins} signals {len(names)} slots, words 13 and 12 hold two"
    return names


def serialize_and_pad(instruction: Instruction, slots: dict, counts: dict):
    serialized = instruction.serialize()
    num_padding = LAYER_STEP_WORD - len(serialized)
    assert num_padding >= 0, f"{instruction} needs {len(serialized)} words, {LAYER_STEP_WORD} are free"
    names = signal_names(instruction) + [None, None]
    wait2 = [slots.get(instruction.wait2, 0), counts.get(instruction.wait2, 0)]
    barrier_words = [slots.get(names[0], 0), slots.get(instruction.wait, 0), counts.get(instruction.wait, 0)]
    return serialized + [0] * num_padding + [instruction.step << 16] + wait2 + [slots.get(names[1], 0)] + barrier_words


def tensorize_instructions(
    globs: BaseGlobals,
    instruction_queues: list[list[Instruction]],
):
    num_sms = globs.sm_count()

    slots, counts = assign_slots([ins for queue in instruction_queues for ins in queue])

    max_queue_len = max(len(queue) for queue in instruction_queues)
    for queue in instruction_queues:
        queue.extend([NoOp()] * (max_queue_len - len(queue)))

    flattened = []
    for queue in instruction_queues:
        flattened.extend(serialize_and_pad(instruction, slots, counts) for instruction in queue) # fixed width rows

    device = globs.device

    serialized = torch.tensor(flattened, dtype=torch.int32, device=device).view(
        num_sms, -1, INTS_PER_INSTRUCTION
    )

    timings = torch.zeros(
        [num_sms, max_queue_len, TIMING_SLOTS],
        dtype=torch.int32,
        device=device,
    )

    globs.instructions = serialized
    globs.timings = timings
    globs.barriers = torch.zeros(len(slots) + 1, dtype=torch.int32, device=device)


def set_queues(g, per_sm: list[torch.Tensor], nslots: int, timings: bool = True):
    """g.instructions from each SM's [n, 16] rows, padded with NoOps (0); g.sm_lens keeps each SM's count for appending"""
    ins = per_sm[0].new_zeros(len(per_sm), max(t.shape[0] for t in per_sm), per_sm[0].shape[1])
    for s, t in enumerate(per_sm):
        ins[s, :t.shape[0]] = t
    set_instructions(g, ins, [t.shape[0] for t in per_sm], nslots, timings)


def set_instructions(g, ins: torch.Tensor, lens: list[int], nslots: int, timings: bool = True):
    """g.instructions = ins [sms, longest, 16], SM s's first lens[s] rows real and the rest NoOps (0)"""
    g.instructions, g.sm_lens = ins, list(lens)
    g.timings = torch.zeros(ins.shape[0], ins.shape[1] if timings else 1, TIMING_SLOTS, dtype=torch.int32,
                            device=ins.device)  # 1 row: record nothing past the first instruction
    g.barriers = torch.zeros(nslots + 1, dtype=torch.int32, device=ins.device)
