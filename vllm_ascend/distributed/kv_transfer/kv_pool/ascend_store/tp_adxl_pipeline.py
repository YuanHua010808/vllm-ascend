"""Overlap the root's next key batch with reads of the completed batch."""
from itertools import accumulate
from time import perf_counter_ns

def safe_key_boundaries(sizes, pointers, lengths):
    """Yield (key index, prefix bytes) at source-disjoint whole-key boundaries."""
    if len(sizes) < 2:
        return
    byte_ends = list(accumulate(map(sum, sizes)))
    # Key boundaries traversed by a connected component of overlapping source
    # ranges cannot separate that component into different GET batches.
    intervals = sorted((pointers[i], pointers[i] + lengths[i], key)
                       for key, indices in enumerate(key_indices(sizes)) for i in indices)
    delta = [0] * (len(sizes) + 1)
    end = -1
    low = high = 0
    for start, stop, key in intervals:
        if start >= end:
            delta[low + 1] += 1
            delta[high + 1] -= 1
            low = high = key
            end = stop
        else:
            end = max(end, stop)
            low, high = min(low, key), max(high, key)
    delta[low + 1] += 1
    delta[high + 1] -= 1
    blocked = 0
    for cut in range(1, len(sizes)):
        blocked += delta[cut]
        left = byte_ends[cut - 1]
        if not blocked and 0 < left < byte_ends[-1]:
            yield cut, left

def key_cut(sizes, pointers, lengths, first_pct=50):
    total = sum(map(sum, sizes))
    boundary = min(safe_key_boundaries(sizes, pointers, lengths),
                   key=lambda item: abs(100 * item[1] - first_pct * total),
                   default=(len(sizes), total))
    return boundary[0]

def key_indices(sizes):
    at = 0
    for row in sizes:
        yield range(at, at + len(row))
        at += len(row)

def prepare(fan, sizes):
    local, remote, lengths, waves = fan.plan
    root = fan.b.tp_rank == fan.b.root_rank
    source = local if root else remote
    if fan.window is None:
        cut = key_cut(sizes, source, lengths, fan.first_pct)
        ends = [cut, len(sizes)] if cut < len(sizes) else [len(sizes)]
    else:
        from .tp_adxl_stream import byte_ends, split_ends
        safe = safe_key_boundaries(sizes, source, lengths)
        if fan.window.chunk_bytes is not None:
            ends = byte_ends(sizes, safe, fan.window.chunk_bytes)
        else:
            ends = split_ends(sizes, safe, fan.window.weights)
        cut = ends[0]
    if fan.b.profile:
        fan.b.last_prepare.update(pipe_a_keys=cut, pipe_a_bytes=sum(map(sum, sizes[:cut])))
        if fan.window is None:
            fan.b.last_prepare["pipe_first_pct"] = fan.first_pct
        elif fan.window.weights:
            weights = fan.window.weights
            fan.b.last_prepare["pipe_first_pct"] = 100 * weights[0] / sum(weights)
        else:
            fan.b.last_prepare["pipe_batch_bytes"] = [
                sum(map(sum, sizes[lo:hi])) for lo, hi in zip([0] + ends[:-1], ends)]
    ranges = zip([0] + ends[:-1], ends)
    batches = []
    offset = 0
    for lo, hi in ranges:
        end = offset + sum(map(len, sizes[lo:hi]))
        subwaves = [(max(s, offset), min(e, end)) for s, e in waves
                    if s < end and e > offset]
        batches.append((lo, hi, subwaves))
        offset = end
    return batches

def execute(owner, keys, addresses, sizes, metrics):
    fan = owner._tp_broadcaster.adxl
    if fan.window is not None:
        return fan.window.execute(owner, keys, addresses, sizes, metrics)
    b = fan.b
    root = b.tp_rank == b.root_rank
    local, remote, lengths, _ = fan.plan
    fan.plan = None
    batches, fan.pipeline_batches = fan.pipeline_batches, None
    get_ns = read_ns = wait_ns = calls = 0
    read_error = None
    ok = True
    metrics["pipe_batches"] = len(batches)
    for idx, (lo, hi, waves) in enumerate(batches):
        ret = None
        if root:
            start = perf_counter_ns()
            try:
                ret = owner.m_store.get(keys[lo:hi], addresses[lo:hi], sizes[lo:hi])
            except Exception:
                import logging
                logging.getLogger(__name__).exception("TP pipeline GET failed for key range %d..%d", lo, hi)
            end = perf_counter_ns()
            get_ns += end - start
            metrics[f"pipe_get{idx}_begin_ns"] = start
            metrics[f"pipe_get{idx}_end_ns"] = end

        start = perf_counter_ns()
        status = b.broadcast_result(ret, hi - lo, src=b.root_rank)
        wait_ns += perf_counter_ns() - start
        if any(code != 0 for code in status):
            ok = False
            break
        if idx == 0:
            metrics["broadcast_begin_ns"] = perf_counter_ns()
        # Root enters the next GET immediately. Each peer calls the next
        # status collective only after completing this synchronous READ.
        if not root and read_error is None:
            start = perf_counter_ns()
            try:
                fan.native.read(local, remote, lengths, waves)
            except Exception as exc:
                read_error = repr(exc)
            end = perf_counter_ns()
            read_ns += end - start
            calls += len(waves)
            metrics[f"pipe_read{idx}_begin_ns"] = start
            metrics[f"pipe_read{idx}_end_ns"] = end

    start = perf_counter_ns()
    errors = b._gather(read_error)
    end = perf_counter_ns()
    if any(errors):
        raise RuntimeError(f"ADXL pipeline read failure by TP rank: {errors}")
    if "broadcast_begin_ns" in metrics:
        metrics["broadcast_end_ns"] = end
        metrics["broadcast_wall_ms"] = (end - metrics["broadcast_begin_ns"]) / 1e6
    metrics.update(root_get_ms=get_ns / 1e6 if root else None, result_wait_ms=wait_ns / 1e6)
    b.last_broadcast.update(mode="adxl_read", hccl_calls=0, entries=len(local),
                            adxl_read_calls=calls, adxl_read_ms=read_ns / 1e6,
                            adxl_ack_ms=(end - start) / 1e6)
    return ok
