"""Full Qwen benchmark on CUDA. Requires CuPy matching the PyTorch CUDA major."""

import argparse
import hashlib
import json
import math
import shutil
import struct
import time
from pathlib import Path

import numpy as np
import torch
import cupy as cp

from bitbudget import QWEN_0_5B as spec, load_reference, load_tokenizer, load_calibration, load_held_out
from bitbudget import Allocation, file_nbytes, uniform_allocation
from bitbudget.damage import (
    _ProxyTotal, _store_tables, _load_checkpoint, _mean_kl, mean_token_kl,
    round_to_nearest_weight, write_json, damage_map, predicted_kl, sample_allocations,
    correlation_summary, _bit_list, prediction_start,
)
from bitbudget.load import sha256_tokens
from bitbudget.sweep import spec_budgets, _store
from bitbudget.quantize import quantize_weight, dequantize_weight
from bitbudget.serialize import MAGIC, _header_bytes
from bitbudget.sizes import weight_payload_nbytes
from bitbudget.report import (
    UNIFORM_RUNGS, KQUANT_TYPES, SCHEMA, baseline_record, parameter_count, kquant_method,
    parse_llama_perplexity, uniform_method, validate_baselines, generate_report,
)

ROOT = Path("results")
WORK = Path(".venv/benchmark")
TABLE = ROOT / "tables.json"
BATCH = 2
CTX = 512
UNITS = spec.units()
KERNEL = cp.RawKernel(Path(__file__).with_name("benchmark_kl.cu").read_text(), "token_kl")


def scores(ref, other, targets=None):
    assert ref.shape == other.shape and ref.is_contiguous() and other.is_contiguous()
    assert ref.dtype == other.dtype == torch.bfloat16 and ref.is_cuda and other.is_cuda
    width = ref.shape[-1]
    n = ref.numel() // width
    if targets is not None:
        assert targets.dtype == torch.long and targets.numel() == n and targets.is_cuda
        targets = targets.contiguous()
    out = torch.empty((n, 2), device="cuda", dtype=torch.float32)
    args = [np.uint64(t.data_ptr() if t is not None else 0) for t in (ref, other, targets, out)]
    with cp.cuda.Stream.from_external(torch.cuda.current_stream()):
        KERNEL((n,), (512,), (*args, np.int32(width)))
    return out.sum(dim=0, dtype=torch.float64)


class Forward:
    """Replay the unmodified decoder suffix, starting at the first affected block."""

    def __init__(self, model, start, example, held=False):
        self.input = example.clone()
        body = model.model
        pos = torch.arange(CTX, device="cuda")[None]
        rotary = body.rotary_emb(self.input, pos)
        self.params = dict(position_ids=pos, position_embeddings=rotary, use_cache=False)
        self.head = model.lm_head.weight.bfloat16()

        def run():
            x = self.input
            for i in range(start, len(body.layers)):
                x = body.layers[i](x, **self.params)
            x = body.norm(x)
            if held:
                x = x[:, prediction_start(CTX):-1]
            return torch.nn.functional.linear(x.bfloat16(), self.head)

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                run()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.output = run()

    def __call__(self, x):
        self.input.copy_(x)
        self.graph.replay()
        return self.output


def calibration(model, ids, check):
    saved = _load_checkpoint(TABLE, spec, ids)
    if saved is None or not saved["units"]:
        raise ValueError("Measure the tied Embedding first with run_unit3_damage")
    rows = saved["units"]
    assert all(row["name"] == u.name for row, u in zip(rows, UNITS))
    body = model.model
    tokens = ids.cuda().split(BATCH)
    hidden = [body.embed_tokens(batch) for batch in tokens]
    final = [body(batch, use_cache=False).last_hidden_state.bfloat16() for batch in tokens]
    for index, layer in enumerate(body.layers):
        start = 1 + 7 * index
        stop = start + 7
        if not check and len(rows) >= stop:
            pos = torch.arange(CTX, device="cuda")[None]
            rotary = body.rotary_emb(hidden[0], pos)
            for n, x in enumerate(hidden):
                hidden[n] = layer(x, position_ids=pos, position_embeddings=rotary, use_cache=False)
            continue
        tick = time.monotonic()
        suffix = Forward(model, index, hidden[0])
        active = UNITS[start:stop] if not check else UNITS[1:2]
        params = {u: model.get_parameter(u.name) for u in active}
        modules = {u: model.get_submodule(u.name.removesuffix(".weight")) for u in active}
        weights = {u: p.clone() for u, p in params.items()}
        matrices = {}
        for u in active:
            array = weights[u].float().cpu().numpy()
            for bit in u.allowed_bits():
                matrix = round_to_nearest_weight(u, array, bit)
                matrices[u, bit] = torch.from_numpy(matrix).cuda()
        proxies = {key: _ProxyTotal() for key in matrices}
        totals = {key: torch.zeros((), dtype=torch.float64, device="cuda") for key in matrices}
        unchanged = {u: torch.equal(weights[u], matrices[u, 16]) for u in active}
        inputs = {}
        for n, x in enumerate(hidden):
            hooks = [
                m.register_forward_pre_hook(lambda mod, args, u=u: inputs.update({u: args[0]}))
                for u, m in modules.items()
            ]
            hidden[n] = layer(x, **suffix.params)
            for hook in hooks:
                hook.remove()
            ref = torch.nn.functional.linear(final[n], suffix.head)
            if n == 0:
                assert torch.equal(suffix(x), ref), "cached Reference differs"
            for u in active:
                bias = modules[u].bias
                bias = None if bias is None else bias.float()
                source = inputs[u].float()
                with torch.autocast("cuda", enabled=False):
                    original = torch.nn.functional.linear(source, weights[u].float(), bias)
                for bit in u.allowed_bits():
                    m = matrices[u, bit]
                    with torch.autocast("cuda", enabled=False):
                        proxies[u, bit].add(original, torch.nn.functional.linear(source, m, bias))
                    if bit == 16 and unchanged[u]:
                        continue
                    params[u].copy_(m)
                    logits = suffix(x)
                    totals[u, bit] += scores(ref, logits)[0]
                    if check and n == 0:
                        expected = mean_token_kl(ref, logits)
                        actual = float(totals[u, bit]) / (BATCH * CTX)
                        print("Torch vs CUDA", bit, expected, actual, flush=True)
                        assert math.isclose(expected, actual, rel_tol=1e-5, abs_tol=2e-7)
                params[u].copy_(weights[u])
        for offset, u in enumerate(active):
            widths = []
            for bit in u.allowed_bits():
                value = _mean_kl(float(totals[u, bit]), ids.numel())
                proxy = proxies[u, bit].result()
                widths.append(dict(bits=bit, kl=value, **vars(proxy)))
            row = dict(name=u.name, kind=u.kind, widths=widths)
            if start + offset < len(rows):
                for a, b in zip(widths, rows[start + offset]["widths"], strict=True):
                    for metric in ("kl", "squared_error", "cosine", "mse"):
                        assert math.isclose(a[metric], b[metric], abs_tol=2e-7, rel_tol=1e-5), (metric,a,b)
            else:
                rows.append(row)
        print("verified",index, len(rows), "units", time.monotonic()-tick, "seconds", flush=True)
        if check:
            return
        _store_tables(TABLE, spec, ids, rows, complete=len(rows)==len(UNITS))
        del suffix, ref, logits, matrices, weights
        torch.cuda.empty_cache()


def signature(allocation):
    return bytes(allocation.bit_width(u) for u in UNITS)


def pack(model):
    """Cache each legal code stream once, plus the exact weights used by the GPU."""
    cache = WORK / "weights"
    cache.mkdir(exist_ok=True)
    fixed = bytearray()
    for tensor in spec.fixed_tensors():
        values = model.get_parameter(tensor.name).bfloat16().cpu().contiguous()
        fixed.extend(values.view(torch.uint16).numpy().tobytes())
    (cache / "fixed").write_bytes(fixed)
    for index, u in enumerate(UNITS):
        weight = model.get_parameter(u.name)
        for bit in u.allowed_bits():
            path = cache / f"{index}-{bit}"
            decoded = path.with_suffix(".decoded")
            if (path.exists() and path.stat().st_size == weight_payload_nbytes(u, bit)
                    and decoded.exists() and decoded.stat().st_size == weight.numel() * weight.element_size()):
                continue
            pieces = [bytearray(), bytearray(), bytearray()]
            with decoded.open("wb") as handle:
                for chunk in weight.split(1024):
                    array = chunk.float().cpu().numpy()
                    q = quantize_weight(array, bit)
                    for dst, src in zip(pieces, (q.codes, q.scale, q.zero), strict=True):
                        dst.extend(src)
                    restored = dequantize_weight(array.shape, q)
                    gpu_input = torch.from_numpy(restored).float().to(weight.dtype)
                    handle.write(gpu_input.view(torch.uint8).numpy().tobytes())
            with path.open("wb") as handle:
                handle.writelines(pieces)
            assert path.stat().st_size == weight_payload_nbytes(u, bit)
    return cache


def write_packed(path, cache, allocation):
    path.parent.mkdir(exist_ok=True, parents=True)
    header = _header_bytes(spec, allocation)
    with path.open("wb") as out:
        out.write(struct.pack("<4sI", MAGIC, len(header)))
        out.write(header)
        for index, bit in enumerate(signature(allocation)):
            with (cache / f"{index}-{bit}").open("rb") as inp:
                shutil.copyfileobj(inp, out, 1 << 20)
        out.write((cache / "fixed").read_bytes())
    assert path.stat().st_size == file_nbytes(spec, allocation)
    return path.stat().st_size


class Scoring:
    """Cache Reference hidden states. Recompute every candidate distribution in full."""
    def __init__(self, model, ids, held):
        self.model = model
        self.cache = pack(model)
        self.streams = []
        self.history = WORK / "scores.json"
        self.done = json.loads(self.history.read_text()) if self.history.exists() else {}
        self.previous = [None] * len(UNITS)
        self.ref_weight = model.lm_head.weight.bfloat16()
        for data, is_test in ((ids, False), (held, True)):
            batches = data.cuda().split(BATCH)
            assert len(batches[-1]) == BATCH
            ref = []
            for batch in batches:
                state = model.model(batch, use_cache=False).last_hidden_state
                if is_test:
                    state = state[:, prediction_start(CTX):-1]
                ref.append(state.bfloat16().contiguous())
            example = model.model.embed_tokens(batches[0])
            graph = Forward(model, 0, example, held=is_test)
            expected = torch.nn.functional.linear(ref[0], self.ref_weight)
            assert torch.equal(graph(example), expected)
            self.streams.append((batches, ref, graph, is_test))

    def evaluate(self, allocation):
        bits = signature(allocation)
        key = hashlib.sha256(bits).hexdigest()
        if key in self.done:
            return self.done[key]
        t0 = time.monotonic()
        for i, bit in enumerate(bits):
            if self.previous[i] == bit:
                continue
            parameter = self.model.get_parameter(UNITS[i].name)
            source = torch.from_file(str(self.cache / f"{i}-{bit}.decoded"),
                                     dtype=parameter.dtype, size=parameter.numel())
            parameter.copy_(source.view_as(parameter))
        result = {}
        for batches, ref, graph, is_test in self.streams:
            graph.head.copy_(self.model.lm_head.weight)
            total = torch.zeros(2, device="cuda", dtype=torch.float64)
            count = 0
            for batch, state in zip(batches, ref, strict=True):
                reference = torch.nn.functional.linear(state, self.ref_weight)
                logits = graph(self.model.model.embed_tokens(batch))
                target = batch[:, prediction_start(CTX)+1:] if is_test else None
                total += scores(reference, logits, target)
                count += logits.shape[0] * logits.shape[1]
                del reference, logits
            kl, nll = total.tolist()
            if is_test:
                result.update(held_out_kl=_mean_kl(kl, count), nll=nll, tokens=count,
                              perplexity=math.exp(nll/count))
            else:
                result["calibration_kl"] = _mean_kl(kl, count)
        self.previous = bits
        self.done[key] = result
        write_json(self.history, self.done)
        print("Scored", len(self.done), key[:10], result, time.monotonic()-t0, flush=True)
        return result


def baselines(runner):
    records = []
    count = parameter_count(spec)
    for decoder, embedding in UNIFORM_RUNGS:
        allocation = uniform_allocation(spec, decoder, embedding)
        name = uniform_method(decoder, embedding)
        size = write_packed(WORK / f"{name}.mpq", runner.cache, allocation)
        result = runner.evaluate(allocation)
        records.append(baseline_record(name, size, result["perplexity"], result["nll"], result["tokens"],
                                      "CUDA BF16 compute, 584 complete WikiText-2 chunks at context 512.", count))
    for name in KQUANT_TYPES:
        info = parse_llama_perplexity((WORK / f"{name}.ppl.log").read_text(encoding="utf-8"))
        assert info["tokens"] == 584*255
        size = (WORK / f"{name}.gguf").stat().st_size
        records.append(baseline_record(kquant_method(name), size, info["wikitext2_ppl"], info["nll"],
                                       info["tokens"], "llama.cpp b13569. " + info["notes"], count))
    doc = dict(model=spec.name, context_length=CTX, dry_run=False, n_parameters=count, records=records, schema=SCHEMA)
    validate_baselines(doc)
    write_json(ROOT / "baselines.json", doc)


def additivity(runner, damage, budgets):
    rows = []
    for index, (budget, allocation) in enumerate(sample_allocations(spec, budgets, n=50, seed=0)):
        scores = runner.evaluate(allocation)
        rows.append(dict(index=index, budget=budget, file_bytes=file_nbytes(spec, allocation),
                         predicted_kl=predicted_kl(spec, damage, allocation), measured_kl=scores["calibration_kl"],
                         held_out_kl=scores["held_out_kl"], perplexity=scores["perplexity"],
                         bits=_bit_list(spec, allocation)))
    predicted = [r["predicted_kl"] for r in rows]
    write_json(ROOT / "additivity.json", dict(
        format=1, kind="additivity", model=spec.name, seed=0, n=50, budgets=budgets, rows=rows,
        summary=correlation_summary(predicted, [r["measured_kl"] for r in rows]),
        held_out_summary=correlation_summary(predicted, [r["held_out_kl"] for r in rows]),
    ))


def search_plan(damage, budget):
    """Reuse CBC results only for the same budget and full measured table."""
    from bitbudget.sweep import _methods
    key = hashlib.sha256(json.dumps(damage, sort_keys=True).encode()).hexdigest()
    path = WORK / f"plan-{budget}-{key}.json"
    if not path.exists():
        methods = _methods(spec, budget, damage, "sweep")
        rows = [[name, dict(a.bits), decoder, embedding] for name, a, decoder, embedding in methods]
        write_json(path, {"methods": rows})
    return [(name, Allocation(bits), d, e) for name, bits, d, e in json.loads(path.read_text())["methods"]]


def sweep(runner, tables, damage, budgets, floor, held_hash):
    inputs = dict(calibration=tables["calibration"], held_out_sha256=held_hash,
                  context_length=CTX, compute_dtype=str(torch.bfloat16),
                  damage_sha256=hashlib.sha256(json.dumps(damage, sort_keys=True).encode()).hexdigest())
    points = []
    for index, budget in enumerate([*budgets, floor]):
        kind = "sweep" if index < len(budgets) else "fp16_floor"
        point = dict(index=index, budget=budget, kind=kind, exact=None, greedy=None, uniform=None)
        methods = (search_plan(damage, budget) if kind == "sweep"
                   else [("uniform", uniform_allocation(spec, 16, 16), 16, 16)])
        for method, allocation, decoder, embedding in methods:
            path = ROOT / "sweep" / f"{kind}-{index:02d}-{method}.mpq"
            size = write_packed(path, runner.cache, allocation)
            assert size <= budget
            metrics = runner.evaluate(allocation)
            point[method] = dict(**metrics, damage=metrics["held_out_kl"], file_bytes=size, st_size=size,
                                 predicted_kl=predicted_kl(spec, damage, allocation), path=str(path),
                                 unspent_bytes=budget-size, decoder_bits=decoder, embedding_bits=embedding,
                                 bits=_bit_list(spec, allocation))
        points.append(point)
        _store(ROOT / "sweep.json", spec, budgets, floor, points, inputs, complete=budget == floor)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["check", "calibrate", "plan", "score", "all"])
    args = parser.parse_args()
    if args.stage == "plan":
        damage = damage_map(json.loads(TABLE.read_text()))
        for budget in spec_budgets(spec)[0]:
            start = time.monotonic()
            print("Solving", budget, flush=True)
            methods = search_plan(damage, budget)
            for name, alloc, _, _ in methods:
                print(name, file_nbytes(spec, alloc), predicted_kl(spec, damage, alloc), flush=True)
            print("Seconds", time.monotonic() - start, flush=True)
        return
    tok = load_tokenizer()
    ids = torch.from_numpy(load_calibration(tok).input_ids)
    model = load_reference().cuda()
    model.model.embed_tokens.float()
    model.model.norm.float()
    for block in model.model.layers:
        block.input_layernorm.float()
        block.post_attention_layernorm.float()
    assert model.model.embed_tokens.weight is model.lm_head.weight
    assert model.config._attn_implementation == "sdpa"
    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        if args.stage != "score":
            calibration(model, ids, args.stage == "check")
        if args.stage in ("score", "all"):
            tables = _load_checkpoint(TABLE, spec, ids)
            damage = damage_map(tables)
            test = load_held_out(tok).input_ids
            held_hash = sha256_tokens(test)
            manifest = json.loads((ROOT / "unit1_loader_verification.json").read_text())
            assert held_hash == manifest["held_out"]["sha256"]
            assert tables["calibration"]["sha256"] == manifest["calibration"]["sha256"]
            held = torch.from_numpy(test[:584*CTX]).reshape(-1, CTX)
            budgets, floor = spec_budgets(spec)
            runner = Scoring(model, ids, held)
            baselines(runner)
            additivity(runner, damage, budgets)
            sweep(runner, tables, damage, budgets, floor, held_hash)
            generate_report(ROOT, ROOT)


if __name__ == "__main__":
    main()
