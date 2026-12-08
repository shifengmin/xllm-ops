#!/usr/bin/env python3
# Copyright 2026 The xLLM Authors. All Rights Reserved.
"""Run with torchrun on 16 idle A3 dies; see the operator README."""

import ctypes as C
import os
import struct

import torch
import torch.distributed as dist
import torch_npu


def api(lib, name, result, *args):
    fn = getattr(lib, name)
    fn.restype = result
    fn.argtypes = args
    return fn


def check(status):
    if status != 0:
        acl = C.CDLL('libascendcl.so')
        detail = api(acl, 'aclGetRecentErrMsg', C.c_char_p)()
        raise RuntimeError(f"CANN status {status}: {detail!r}")


class NativePrefill:
    def __init__(self):
        vendor = C.CDLL(os.environ['MEGAMOE_PREFILL_OPAPI'])
        acl = C.CDLL('libopapi.so')
        ptr, dims, size = C.c_void_p, C.POINTER(C.c_int64), C.c_uint64
        self.tensor = api(acl, 'aclCreateTensor', ptr, dims, size, C.c_int, dims,
                          C.c_int64, C.c_int, dims, size, ptr)
        self.list = api(acl, 'aclCreateTensorList', ptr, C.POINTER(ptr), size)
        self.destroy_tensor = api(acl, 'aclDestroyTensor', C.c_int, ptr)
        self.destroy_list = api(acl, 'aclDestroyTensorList', C.c_int, ptr)
        self.prepare = api(vendor, 'aclnnMegaMoeA3PrefillGetWorkspaceSize', C.c_int,
                           *([ptr] * 9), C.c_int64, C.c_double, ptr, ptr, C.POINTER(size), C.POINTER(ptr))
        self.launch = api(vendor, 'aclnnMegaMoeA3Prefill', C.c_int, ptr, size, ptr, ptr)

    def run(self, ctx, x, ids, probs, w1, w2, s1, s2, mask, ccl_bytes, reject=False):
        y = torch.empty_like(x)
        counts = torch.empty((18,), dtype=torch.int32, device=x.device)
        tensors, lists = [], []

        def tensor(t, nz=False):
            if t is None:
                return None
            dtype = {torch.bfloat16: 27, torch.int8: 2, torch.int32: 3,
                     torch.float32: 0, torch.uint64: 10}[t.dtype]
            dim = (C.c_int64 * t.ndim)(*t.shape)
            stride = (C.c_int64 * t.ndim)(*t.stride())
            storage = (C.c_int64 * 1)(t.numel())
            handle = self.tensor(dim, t.ndim, dtype, stride, 0, 29 if nz else 2,
                                 storage, 1, t.data_ptr())
            assert handle is not None
            return handle

        def single(t):
            handle = tensor(t)
            if handle is not None:
                tensors.append(handle)
            return handle

        def sequence(ts, nz=False):
            elems = [tensor(t, nz) for t in ts]
            handle = self.list((C.c_void_p * len(elems))(*elems), len(elems))
            if handle is None:
                for elem in elems:
                    self.destroy_tensor(elem)
                raise RuntimeError('aclCreateTensorList failed')
            lists.append(handle)
            return handle

        try:
            args = (single(ctx), single(x), single(ids), single(probs), sequence(w1, True),
                    sequence(w2, True), sequence(s1), sequence(s2), single(mask))
            size, executor = C.c_uint64(), C.c_void_p()
            status = self.prepare(*args, ccl_bytes, 10.0, single(y), single(counts),
                                  C.byref(size), C.byref(executor))
            if reject:
                assert status != 0, 'invalid launch passed workspace preparation'
                return None
            check(status)
            ws = torch.empty((size.value,), dtype=torch.uint8, device=x.device)
            check(self.launch(ws.data_ptr(), size, executor, torch.npu.current_stream().npu_stream))
            torch.npu.synchronize()
            return y, counts
        finally:
            for handle in lists:
                self.destroy_list(handle)
            for handle in tensors:
                self.destroy_tensor(handle)


def create_context(group_name, rank, device):
    hccl, fwk = C.CDLL('libhccl.so'), C.CDLL('libhccl_fwk.so')
    ptr = C.c_void_p
    out = C.POINTER(ptr)
    comm, args, kfc = ptr(), ptr(), ptr()
    check(api(fwk, 'HcclCommGetHandleWithName', C.c_int, C.c_char_p, out)(group_name.encode(), C.byref(comm)))
    check(api(hccl, 'HcclKfcAllocOpArgs', C.c_int, out)(C.byref(args)))
    try:
        check(api(hccl, 'HcclKfcOpArgsSetCommEngine', C.c_int, ptr, C.c_uint8)(args, 4))
        alg = C.create_string_buffer(b'AlltoAll=level0:fullmesh;level1:pairwise')
        check(api(hccl, 'HcclKfcOpArgsSetAlgConfig', C.c_int, ptr, C.c_char_p)(args, alg))
        check(api(hccl, 'HcclCreateOpResCtx', C.c_int, ptr, C.c_uint8, ptr, out)(comm, 8, args, C.byref(kfc)))
    finally:
        check(api(hccl, 'HcclKfcFreeOpArgs', C.c_int, ptr)(args))
    local_buffer, size = ptr(), C.c_uint64()
    get_buffer = api(hccl, 'HcclGetHcclBuffer', C.c_int, ptr, out, C.POINTER(C.c_uint64))
    check(get_buffer(comm, C.byref(local_buffer), C.byref(size)))
    # The native operator consumes only the stable KFC prefix.
    raw = bytearray(struct.pack('<IIQ', rank, 0, kfc.value))
    return torch.frombuffer(raw, dtype=torch.int32).to(device), size.value


def main():
    rank = int(os.environ['LOCAL_RANK'])
    assert int(os.environ['WORLD_SIZE']) == 16 and int(os.environ['RANK']) == rank
    torch_npu.npu.set_device(rank)
    device = torch.device('npu', rank)
    options = torch_npu._C._distributed_c10d.ProcessGroupHCCL.Options()
    options.hccl_config = {'hccl_buffer_size': 512}
    dist.init_process_group('hccl', pg_options=options)
    try:
        group = dist.new_group(list(range(16)), pg_options=options)
        dist.all_reduce(torch.ones(1, dtype=torch.int32, device=device), group=group)
        torch.npu.synchronize()
        name = group._get_backend(torch.device('npu')).get_hccl_comm_name(rank, init_comm=False)
        ctx, ccl_bytes = create_context(name, rank, device)
        native = NativePrefill()
        w1 = torch.zeros((4096, 4096), dtype=torch.int8, device=device)
        w2 = torch.zeros((2048, 4096), dtype=torch.int8, device=device)
        idx = torch.arange(2048, device=device)
        w1[idx, idx] = 1
        w1[idx, idx + 2048] = 1
        w2[idx, idx] = 1
        weights = [[torch_npu.npu_format_cast(w, 29)] * 18 for w in (w1, w2)]
        scales = [torch.ones(4096, dtype=torch.float32, device=device).view(torch.int32)
                  .to(torch.int64).view(torch.uint64)] * 18
        for m, masked in ((1, False), (1025, True), (4096, False), (1, False)):
            x = torch.ones((m, 4096), dtype=torch.bfloat16, device=device)
            ids = ((torch.arange(m, dtype=torch.int32, device=device)[:, None] + rank * 17 +
                    torch.arange(8, dtype=torch.int32, device=device)[None, :] * 29) % 288).contiguous()
            probs = torch.full((m, 8), 0.125, dtype=torch.float32, device=device)
            active = 0 if masked and rank == 0 else m - int(masked)
            mask = (torch.arange(m, device=device) < active).to(torch.int8) if masked else None
            counts = torch.bincount(ids[:active].cpu().reshape(-1).long(), minlength=288)
            counts = counts.to(device=device, dtype=torch.int32)
            dist.all_reduce(counts, group=group)
            args = (ctx, x, ids, probs, *weights, scales, scales, mask)
            if m == 1:
                native.run(*args, 0, reject=True)
            y, got = native.run(*args, ccl_bytes)
            assert torch.equal(counts[rank * 18:(rank + 1) * 18].cpu(), got.cpu())
            got_y = y.cpu().float()
            assert torch.isfinite(got_y).all()
            torch.testing.assert_close(got_y[:active, :2048],
                                       torch.full((active, 2048), 0.7310586), atol=0.015, rtol=0)
            assert torch.count_nonzero(got_y[active:]) == 0
            assert torch.count_nonzero(got_y[:, 2048:]) == 0
            dist.barrier(group=group)
            if rank == 0:
                print(f'M={m}, mask={masked}: output and expert counts passed', flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
