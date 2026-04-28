"""Local search post-processing for FJSP schedules.

Operators:
  1. Swap two adjacent ops on the same machine (critical-path guided)
  2. Reassign an operation to an alternative machine
"""

import numpy as np
import torch


def _to_np(t):
    if isinstance(t, torch.Tensor):
        return t.cpu().numpy()
    return np.asarray(t)


class FJSPSchedule:
    """Extract and manipulate a complete FJSP schedule for local search."""

    def __init__(self, schedules, proc_times, ope_ma_adj,
                 num_ope_biases, end_ope_biases, num_jobs, num_mas):
        self.num_jobs = num_jobs
        self.num_mas = num_mas
        self.num_opes = int(schedules.shape[0])

        self.proc_times = _to_np(proc_times)
        self.ope_ma_adj = _to_np(ope_ma_adj)

        # Extract assignments
        self.ope_to_ma = {}
        for ope in range(self.num_opes):
            if schedules[ope, 0] == 1:
                self.ope_to_ma[ope] = int(schedules[ope, 1])
        self.num_scheduled = len(self.ope_to_ma)

        # Per-machine sequences sorted by start time
        ope_start = {}
        for ope in self.ope_to_ma:
            ope_start[ope] = float(schedules[ope, 2])

        self.ma_sequences = [[] for _ in range(num_mas)]
        for ope, ma in self.ope_to_ma.items():
            self.ma_sequences[ma].append(ope)
        for ma in range(num_mas):
            self.ma_sequences[ma].sort(key=lambda o: ope_start[o])

        self.num_ope_biases = _to_np(num_ope_biases).astype(int)
        self.end_ope_biases = _to_np(end_ope_biases).astype(int)

        self.makespan = self.compute_makespan(self.ma_sequences, self.ope_to_ma)

    # ---- helpers ----

    def _get_job(self, ope):
        for j in range(self.num_jobs):
            if self.num_ope_biases[j] <= ope <= self.end_ope_biases[j]:
                return j
        return 0

    def _build_predecessors(self, ma_sequences, ope_to_ma):
        job_prev = {}
        ma_prev = {}
        for j in range(self.num_jobs):
            prev = None
            for ope in range(self.num_ope_biases[j], self.end_ope_biases[j] + 1):
                if ope in ope_to_ma:
                    if prev is not None:
                        job_prev[ope] = prev
                    prev = ope
        for ma in range(self.num_mas):
            prev = None
            for ope in ma_sequences[ma]:
                if prev is not None:
                    ma_prev[ope] = prev
                prev = ope
        return job_prev, ma_prev

    def compute_makespan(self, ma_sequences, ope_to_ma):
        """Compute makespan by longest-path relaxation on the schedule DAG."""
        if not ope_to_ma:
            return 0.0
        job_prev, ma_prev = self._build_predecessors(ma_sequences, ope_to_ma)
        end_times = np.zeros(self.num_opes)
        n = len(ope_to_ma)
        for _ in range(n):
            changed = False
            for ope, ma in ope_to_ma.items():
                start = 0.0
                if ope in job_prev:
                    start = max(start, end_times[job_prev[ope]])
                if ope in ma_prev:
                    start = max(start, end_times[ma_prev[ope]])
                new_end = start + self.proc_times[ope, ma]
                if abs(new_end - end_times[ope]) > 1e-9:
                    end_times[ope] = new_end
                    changed = True
            if not changed:
                break
        return float(max(end_times))

    # ---- critical path ----

    def compute_critical_path(self):
        """Return set of operations on the critical path."""
        if not self.ope_to_ma:
            return set()
        job_prev, ma_prev = self._build_predecessors(self.ma_sequences, self.ope_to_ma)

        # Forward: earliest end times
        forward_end = np.zeros(self.num_opes)
        for _ in range(self.num_scheduled):
            changed = False
            for ope, ma in self.ope_to_ma.items():
                s = 0.0
                if ope in job_prev:
                    s = max(s, forward_end[job_prev[ope]])
                if ope in ma_prev:
                    s = max(s, forward_end[ma_prev[ope]])
                e = s + self.proc_times[ope, ma]
                if abs(e - forward_end[ope]) > 1e-9:
                    forward_end[ope] = e
                    changed = True
            if not changed:
                break
        ms = float(max(forward_end))

        # Build successors
        job_succ = {}
        ma_succ = {}
        for ope, prev in job_prev.items():
            job_succ.setdefault(prev, []).append(ope)
        for ope, prev in ma_prev.items():
            ma_succ.setdefault(prev, []).append(ope)

        # Backward: latest start times
        latest_start = np.full(self.num_opes, ms)
        # Init: terminal ops have no successors
        for ope in self.ope_to_ma:
            if ope not in job_succ and ope not in ma_succ:
                latest_start[ope] = ms - self.proc_times[ope, self.ope_to_ma[ope]]

        for _ in range(self.num_scheduled):
            changed = False
            for ope in self.ope_to_ma:
                ma = self.ope_to_ma[ope]
                # For each successor, predecessor latest start <= succ latest start - pred proc_time
                new_val = ms
                has_constraint = False
                for succ in job_succ.get(ope, []):
                    if succ in self.ope_to_ma:
                        new_val = min(new_val, latest_start[succ] - self.proc_times[ope, ma])
                        has_constraint = True
                for succ in ma_succ.get(ope, []):
                    if succ in self.ope_to_ma:
                        new_val = min(new_val, latest_start[succ] - self.proc_times[ope, ma])
                        has_constraint = True
                if has_constraint:
                    if abs(new_val - latest_start[ope]) > 1e-9:
                        latest_start[ope] = new_val
                        changed = True
            if not changed:
                break

        # Forward: earliest start times
        earliest_start = np.zeros(self.num_opes)
        for _ in range(self.num_scheduled):
            changed = False
            for ope in self.ope_to_ma:
                s = 0.0
                if ope in job_prev:
                    s = max(s, forward_end[job_prev[ope]])
                if ope in ma_prev:
                    s = max(s, forward_end[ma_prev[ope]])
                if abs(s - earliest_start[ope]) > 1e-9:
                    earliest_start[ope] = s
                    changed = True
            if not changed:
                break

        critical = set()
        for ope in self.ope_to_ma:
            if abs(earliest_start[ope] - latest_start[ope]) < 1e-4:
                critical.add(ope)
        return critical

    # ---- search operators ----

    def try_adjacent_swaps(self, max_iter=500):
        """Systematically try all adjacent swaps where at least one op is critical.
        Accept any that improve makespan. Repeat until no improvement."""
        improved = True
        total_accepted = 0
        iterations = 0

        while improved and iterations < max_iter:
            improved = False
            iterations += 1

            critical = self.compute_critical_path()

            for ma in range(self.num_mas):
                seq = self.ma_sequences[ma]
                if len(seq) < 2:
                    continue

                for i in range(len(seq) - 1):
                    ope_a, ope_b = seq[i], seq[i + 1]

                    # Must have at least one critical op
                    if ope_a not in critical and ope_b not in critical:
                        continue

                    # Same-job ops can't be swapped (creates precedence violation)
                    job_a, job_b = self._get_job(ope_a), self._get_job(ope_b)
                    if job_a == job_b:
                        continue

                    # Evaluate swap
                    new_seq = seq.copy()
                    new_seq[i], new_seq[i + 1] = new_seq[i + 1], new_seq[i]
                    new_seqs = [s.copy() for s in self.ma_sequences]
                    new_seqs[ma] = new_seq

                    new_ms = self.compute_makespan(new_seqs, self.ope_to_ma)
                    if new_ms < self.makespan - 0.01:
                        self.ma_sequences = new_seqs
                        self.makespan = new_ms
                        total_accepted += 1
                        improved = True
                        break  # restart scan with new critical path

                if improved:
                    break

        return total_accepted

    def try_reassign(self, max_iter=500):
        """Try reassigning operations to alternative machines.
        For each op on the critical path, try all alternative machines and insertion positions."""
        improved = True
        total_accepted = 0
        iterations = 0

        while improved and iterations < max_iter:
            improved = False
            iterations += 1

            critical = self.compute_critical_path()
            if not critical:
                break

            # Process critical ops first, then others
            priority = sorted(critical) + [o for o in self.ope_to_ma if o not in critical]

            for ope in priority:
                old_ma = self.ope_to_ma[ope]
                alt_mas = [m for m in range(self.num_mas)
                           if m != old_ma and self.ope_ma_adj[ope, m] > 0]
                if not alt_mas:
                    continue

                best_new_ms = self.makespan
                best_ma = old_ma
                best_seq = None

                # Remove ope from old machine
                base_seqs = [s.copy() for s in self.ma_sequences]
                base_seqs[old_ma] = [o for o in base_seqs[old_ma] if o != ope]

                for new_ma in alt_mas:
                    new_ope_to_ma = dict(self.ope_to_ma)
                    new_ope_to_ma[ope] = new_ma

                    # Try all insertion positions on new machine
                    seq = base_seqs[new_ma]
                    for pos in range(len(seq) + 1):
                        test_seq = seq[:pos] + [ope] + seq[pos:]
                        test_seqs = [s.copy() for s in base_seqs]
                        test_seqs[new_ma] = test_seq
                        ms = self.compute_makespan(test_seqs, new_ope_to_ma)
                        if ms < best_new_ms - 0.01:
                            best_new_ms = ms
                            best_ma = new_ma
                            best_seq = test_seq

                if best_ma != old_ma and best_new_ms < self.makespan - 0.01:
                    base_seqs[best_ma] = best_seq
                    self.ma_sequences = base_seqs
                    self.ope_to_ma[ope] = best_ma
                    self.makespan = best_new_ms
                    total_accepted += 1
                    improved = True
                    break  # restart with new critical path

        return total_accepted

    def local_search(self, swap_iter=500, reassign_iter=500):
        """Run iterative local search: alternating swap and reassign until no improvement.

        Returns:
            (initial_makespan, final_makespan, n_swaps, n_reassigns)
        """
        initial = self.makespan
        total_swaps = 0
        total_reassign = 0

        # Iterate until no improvement from either operator
        for _ in range(10):
            n = self.try_adjacent_swaps(max_iter=swap_iter)
            total_swaps += n
            n = self.try_reassign(max_iter=reassign_iter)
            total_reassign += n
            if n == 0:
                break  # no more improvement from reassign => local optimum

        return initial, self.makespan, total_swaps, total_reassign
