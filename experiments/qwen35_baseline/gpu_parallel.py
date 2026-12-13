"""Independent GPU inference processes, shared case cache, parent-only aggregation."""
import os
import json
import time
import multiprocessing as mp
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from joint_parallel import JointEngine, atomic_json

def available_cpus():
    return len(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else (os.cpu_count() or 1)

def worker(job):
    # Spawn, never fork a CUDA context. Each process has its own model and CUDA stream.
    import torch
    from peft import PeftModel
    from transformers import AutoProcessor
    from model_utils import load_qwen_model
    rank=job["rank"]
    torch.set_num_threads(max(1,job["cpu_threads"]))
    torch.cuda.set_device(0)
    adapter=Path(job["adapter"])
    model_dir=Path(job["model_dir"])
    output=Path(job["output"])
    status=output/f"gpu_worker_{rank}.json"
    atomic_json(status,{"status":"loading","rank":rank,"n":len(job["records"])})
    # Stagger model loading until the preceding process has finished loading.
    if rank:
        previous=output/f"gpu_worker_{rank-1}.json"
        deadline=time.monotonic()+1800
        while True:
            if previous.exists():
                state=json.loads(previous.read_text()).get("status")
                if state in ("running","completed"):
                    break
                if state=="failed":
                    raise RuntimeError("Previous GPU worker failed to load")
            if time.monotonic()>deadline:
                raise RuntimeError("Timed out waiting for preceding GPU worker")
            time.sleep(2)
    try:
        processor=AutoProcessor.from_pretrained(str(adapter if (adapter/"tokenizer_config.json").is_file() else model_dir),local_files_only=True)
        model=load_qwen_model(model_dir,job["mode"],training=False,force_gpu=True)
        model=PeftModel.from_pretrained(model,str(adapter),is_trainable=False)
        model.eval()
        model.config.use_cache=True
        engine=JointEngine(model,processor,job["max_tokens"],job["cpu_threads"],job["batch_size"])
        try:
            atomic_json(status,{"status":"running","rank":rank,"n":len(job["records"])})
            print(f"[GPU worker {rank}] pid={os.getpid()} model={model.device} allocated={torch.cuda.memory_allocated()/2**30:.2f} GiB",flush=True)
            # Batch-1 is the default; explicit batching must pass validation parity per replica.
            parity=output/f"batch_parity_worker_{rank}.json"
            if parity.exists():
                engine.batch_enabled=json.loads(parity.read_text())["enabled"]
            else:
                engine.parity(job["parity_records"],parity)
            engine.run(job["records"],output/"raw_cache",progress_prefix=f"GPU worker {rank}")
        finally:
            engine.close()
        atomic_json(status,{"status":"completed","rank":rank,"n":len(job["records"]),
                            "peak_allocated_gib":torch.cuda.max_memory_allocated()/2**30,
                            "peak_reserved_gib":torch.cuda.max_memory_reserved()/2**30})
        return rank
    except BaseException as exc:
        atomic_json(status,{"status":"failed","rank":rank,"error":str(exc)[:1000]})
        raise

def run_gpu_workers(args,records,parity_records,adapter_path,output):
    # Static disjoint round-robin shards. Reuse valid raw cache on restart.
    import torch
    n=min(args.gpu_workers,len(records))
    total=torch.cuda.get_device_properties(0).total_memory
    free,_=torch.cuda.mem_get_info(0)
    # Conservative BF16 allowance per process including adapter and generation headroom.
    required=(28 if args.finetune_mode=="bf16_lora" else 12)*2**30*n
    if free<required:
        raise RuntimeError(f"GPU free {free/2**30:.1f} GiB, requested {n} workers require conservative {required/2**30:.1f} GiB; reduce --gpu-workers or release GPU memory")
    threads=max(1,available_cpus()//n) if args.workers==0 else args.workers
    print(f"[GPU parallel] workers={n}, CPU threads per worker={threads}, batch={args.batch_size}, free={free/2**30:.1f}/{total/2**30:.1f} GiB",flush=True)
    for rank in range(n):
        atomic_json(output/f"gpu_worker_{rank}.json",{"status":"queued","rank":rank})
    jobs=[dict(rank=rank,records=records[rank::n],parity_records=parity_records,
               adapter=str(adapter_path),model_dir=str(args.model_dir),output=str(output),
               mode=args.finetune_mode,max_tokens=args.max_new_tokens_joint,
               batch_size=args.batch_size,cpu_threads=threads) for rank in range(n)]
    with ProcessPoolExecutor(max_workers=n,mp_context=mp.get_context("spawn")) as pool:
        futures=[pool.submit(worker,j) for j in jobs]
        for f in futures:
            f.result()
    results=[]
    for r in records:
        case=str(r["case_id"])
        row=json.loads((output/"raw_cache"/(case+".json")).read_text())
        if row["case_id"]!=case or not isinstance(row["raw"],str):
            raise RuntimeError(f"Invalid cache for {case}")
        results.append(row["raw"])
    if len(results)!=len(records) or len({str(r["case_id"]) for r in records})!=len(records):
        raise RuntimeError("Incomplete or duplicate evaluation coverage")
    return results
