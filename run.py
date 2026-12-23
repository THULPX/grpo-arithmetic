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
seed = int(os.environ.get("GRPO_SEED", "42"))
out = Path("results") if seed == 42 else Path("results") / f"seed{seed}"
out.mkdir(exist_ok=True)
torch.manual_seed(seed)
path = "SmolLM2-135M"
tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
base = AutoModelForCausalLM.from_pretrained(
    path, local_files_only=True, torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32
).to(device)
net = get_peft_model(
    base,
    LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "v_proj"],
        layers_to_transform=list(range(18, 30)),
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


evaluate("base", 0.0)
for mode in ["sft", "dpo", "grpo", "staged"]:
    if mode != "sft":
        set_peft_model_state_dict(net, sft)
    torch.manual_seed(1984 + seed)
    opt = torch.optim.AdamW(
        [p for p in net.parameters() if p.requires_grad], lr=0.00045 if mode == "sft" else 0.00012
    )
    start = time.perf_counter()
    steps = 120 if mode == "sft" else 80
    net.train()
    for step in range(steps):
        idx = torch.randint(len(train), (24,), device=device)
        ans = y[idx, None]
        lp = logprob(idx)
        kl = lp.new_zeros(())
        reward = lp.new_zeros(())
        if mode == "sft":
            loss = -lp.gather(1, ans).mean()
        else:
            old = ref[idx]
            kl = (lp.exp() * (lp - old)).sum(1).mean()
            if mode == "dpo":
                wrong = (ans + torch.randint(1, 10, ans.shape, device=device)) % 10
                score = lp - old
                loss = -torch.nn.functional.logsigmoid(
                    0.2 * (score.gather(1, ans) - score.gather(1, wrong))
                ).mean()
            else:
                # Same-prompt on-policy samples, one gradient update as in TRL 0.15.
                samples = torch.multinomial(lp.detach().exp(), 8, replacement=True)
                err = (samples - ans).abs().float()
                r = (err == 0).float()
                if mode == "staged" and step < 40:
                    r = 0.4 * r + 0.6 * (1 - err / 9)
                advantage = (r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + 1e-4)
                token_lp = lp.gather(1, samples)
                ratio = (token_lp - token_lp.detach()).exp()
                loss = -(ratio * advantage).mean() + 0.04 * kl
                reward = r.mean()
        opt.zero_grad()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        hist.append([mode, step, loss.item(), kl.item(), reward.item(), norm.item()])
        if step % 20 == 0:
            print(hist[-1], flush=True)
    current = evaluate(mode, time.perf_counter() - start)
    if mode == "sft":
        ref = current.detach().clone()
        sft = {k: v.detach().clone() for k, v in get_peft_model_state_dict(net).items()}
    pd.DataFrame(
        hist, columns=["mode", "step", "loss", "kl_to_sft", "sample_reward", "grad_before_clip"]
    ).to_csv(out / "training.csv", index=False)
if device == "cuda":
    print("peak MiB", torch.cuda.max_memory_allocated() / 2**20)
