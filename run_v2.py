"""One-token arithmetic GRPO on a fixed support. Compare independent branches from SFT."""

import os, time, random
from pathlib import Path

os.chdir(Path(__file__).parent)
os.environ["USE_TF"] = "0"
import torch, numpy as np, pandas as pd
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import get_peft_model, LoraConfig, get_peft_model_state_dict, set_peft_model_state_dict

torch.set_num_threads(4)
device = "cuda" if torch.cuda.is_available() else "cpu"

import sys

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 42
out = Path("results_v2") / str(seed)
out.mkdir(exist_ok=True, parents=True)
torch.manual_seed(seed)
path = "SmolLM2-135M"
tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
base = AutoModelForCausalLM.from_pretrained(
    path, local_files_only=True, torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32
).to(device)
net = get_peft_model(
    base,
    LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "v_proj"],
        layers_to_transform=list(range(0, 30, 2)),
        lora_dropout=0.0,
        task_type="CAUSAL_LM",
    ),
)
net.print_trainable_parameters()
# Test all permutations sharing the same sorted addends in the same partition.
items = [
    (a, b, c) for a in range(10) for b in range(a, 10) for c in range(10) if 0 <= a + b - c < 10
]
random.Random(701).shuffle(items)
train = items[80:]
test = items[:80]
prompts = [f"{a} + {b} - {c} =" for a, b, c in train + test]
ids = torch.tensor([tok.encode(s, add_special_tokens=False) for s in prompts], device=device)
y = torch.tensor([a + b - c for a, b, c in train + test], device=device)
digits = [tok.encode(str(i), add_special_tokens=False) for i in range(10)]
assert all(len(d) == 1 for d in digits)
vocab = torch.tensor(digits, device=device).flatten()
print(device, len(train), len(test), prompts[0], vocab)


def logprob(idx):
    hidden = base.model(input_ids=ids[idx], use_cache=False).last_hidden_state[:, -1]
    return (hidden @ base.lm_head.weight[vocab].T).float().log_softmax(-1)


@torch.no_grad()
def distribution():
    net.eval()
    return torch.cat([logprob(batch) for batch in torch.arange(len(ids), device=device).split(32)])


rows = []
hist = []
predictions = pd.DataFrame({"question": prompts[-80:], "truth": y[-80:].tolist()})


def evaluate(mode, elapsed):
    p = distribution()
    assert torch.isfinite(p).all()
    guess = p[-80:].argmax(1)
    predictions[mode] = guess.tolist()
    err = (guess - y[-80:]).abs().float()
    row = dict(
        mode=mode,
        correct=int((err == 0).sum()),
        n=80,
        accuracy=(err == 0).float().mean().item(),
        mae=err.mean().item(),
        nll=-p[-80:].gather(1, y[-80:, None]).mean().item(),
        seconds=elapsed,
    )
    print(row, flush=True)
    rows.append(row)
    pd.DataFrame(rows).to_csv(out / "runs.csv", index=False)
    predictions.to_csv(out / "predictions.csv", index=False)
    if mode != "base":
        net.save_pretrained(out / mode, save_embedding_layers=False)
    return p[: len(train)]


# Ordinal loss penalizes cumulative probability on the wrong side of each digit.
def ordinal(lp, ans):
    cdf = lp.exp().cumsum(1)[:, :9]
    return (cdf - (torch.arange(9, device=device) >= ans).float()).square().sum(1).mean()


evaluate("base", 0.0)
for mode in ["ordinal_sft", "continue_sft", "hybrid"]:
    if mode != "ordinal_sft":
        set_peft_model_state_dict(net, sft)
    torch.manual_seed(seed + 1984)
    steps = 320 if mode == "ordinal_sft" else 80
    opt = torch.optim.AdamW(
        [v for v in net.parameters() if v.requires_grad], lr=0.0005 if steps == 320 else 0.00010
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, steps, eta_min=opt.param_groups[0]["lr"] * 0.2
    )
    net.train()
    start = time.perf_counter()
    for step in range(steps):
        idx = torch.randint(len(train), (32,), device=device)
        ans = y[idx, None]
        lp = logprob(idx)
        sup = -lp.gather(1, ans).mean() + 0.8 * ordinal(lp, ans)
        kl = lp.new_zeros(())
        score = lp.new_zeros(())
        if mode != "ordinal_sft":
            kl = (lp.exp() * (lp - ref[idx])).sum(1).mean()
        loss = sup
        if mode == "hybrid":
            sampled = torch.multinomial(lp.detach().exp(), 16, replacement=True)
            error = (sampled - ans).abs()
            reward = (error == 0).float() + 0.3 * torch.exp(-error.float())
            adv = (reward - reward.mean(1, keepdim=True)) / (reward.std(1, keepdim=True) + 1e-4)
            chosen = lp.gather(1, sampled)
            loss = 0.4 * sup - ((chosen - chosen.detach()).exp() * adv).mean() + 0.08 * kl
            score = reward.mean()
        opt.zero_grad()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        scheduler.step()
        hist.append([mode, step, loss.item(), kl.item(), score.item(), norm.item()])
        if step % 40 == 0:
            print(hist[-1], flush=True)
    current = evaluate(mode, time.perf_counter() - start)
    if mode == "ordinal_sft":
        ref = current.detach().clone()
        sft = {k: v.detach().clone() for k, v in get_peft_model_state_dict(net).items()}
    pd.DataFrame(hist, columns=["mode", "step", "loss", "kl", "reward", "norm"]).to_csv(
        out / "training.csv", index=False
    )
if device == "cuda":
    print("peak MiB", torch.cuda.max_memory_allocated() / 2**20)
