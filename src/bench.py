import time, torch

def count_params(m):
    return sum(p.numel() for p in m.parameters()) / 1e6

def benchmark(model, make_batch, loss_fn, batch_size=32, warmup=5, iters=20, name="model"):
    dev = "cuda"
    model = model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    batch = make_batch(batch_size, dev)
    res = {"name": name, "params_M": round(count_params(model), 2), "batch": batch_size}

    # inference
    model.eval()
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        for _ in range(warmup): model(*batch)
        torch.cuda.synchronize(); t = time.time()
        for _ in range(iters): model(*batch)
        torch.cuda.synchronize(); dt = time.time() - t
    res["infer_img_per_s"] = round(batch_size * iters / dt, 1)
    res["infer_mem_GB"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)

    # one training step (forward + backward + optimizer)
    model.train()
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    def step():
        opt.zero_grad(set_to_none=True)
        loss_fn(model(*batch)).backward()
        opt.step()
    for _ in range(warmup): step()
    torch.cuda.synchronize(); t = time.time()
    for _ in range(iters): step()
    torch.cuda.synchronize(); dt = time.time() - t
    res["train_img_per_s"] = round(batch_size * iters / dt, 1)
    res["train_mem_GB"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    return res
