"""Build demo.html from a small matched subset, without training or editing results.

From DT in the archived Python 3.11 environment, run
python demo/build.py --gym <archived gym directory> --data E:/project
To rebuild just the page, use python demo/build.py --render.
"""
import argparse
import csv
import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache/demo-recordings.json"
ALGOS = ("PSO", "ES", "DE", "CMAES")
FUNCTIONS = (1, 3, 8)


def select_runs(path):
    # The first held-out run per instance common to both evaluation splits.
    with ZipFile(path) as archive:
        names = archive.namelist()
    test = np.random.RandomState(42).permutation(len(names))[:192]
    pairs = [tuple(map(int, re.search(r"instance_(\d+)_run_(\d+)", names[i]).groups())) for i in test]
    return [next(p for p in pairs if p[0] == instance) for instance in (9, 10)]


def archived(folder, data, fid, ids):
    import pickletools
    from decision_transformer.models.decision_transformer import DecisionTransformer
    latest = max(folder.glob("model_iteration_*.pth"), key=lambda p: int(p.stem.split("_")[-1]))
    weights = torch.load(latest, weights_only=True, map_location="cpu")["model_state_dict"]
    model = DecisionTransformer(state_dim=10, max_length=50, max_ep_len=len(weights["embed_timestep.weight"]),
                                n_head=16, hidden_size=256, n_layer=8, n_inner=1024, activation_function="relu",
                                n_positions=1024, resid_pdrop=.2, attn_pdrop=.2).eval()
    model.load_state_dict(weights)
    stats = (folder/"train_stats.pkl").read_bytes()
    mu, sd = [np.frombuffer(arg, "<f4") for _, arg, _ in pickletools.genops(stats)
              if isinstance(arg, bytes) and len(arg) == 40]
    sd = sd + 1e-6
    obj = [ioh.get_problem(fid, i, 10) for i, _ in ids]
    opt = np.array([p.optimum.y for p in obj])
    states = torch.from_numpy((data[:, :, :10].astype("f")-mu)/sd)
    y = data[:, :, 10].astype("f")
    initial = torch.from_numpy(opt.astype("f")[:, None]-y)

    def call(x, rtg):
        ts = torch.arange(1, x.size(1)+1).repeat(len(x), 1)
        return model(x, None, rtg, ts, torch.ones_like(rtg))[0]

    direct = call(states[:, :50], initial[:, :50])
    # Stack the independent recursive and teacher-forced sequences on the batch axis.
    n = len(data)
    seq = states.repeat(2, 1, 1)
    rtg = torch.tensor((opt[:, None]-y).astype("f")).repeat(2, 1)
    rtg[:, 0] = initial[:, 0].repeat(2)
    teacher = []
    for t in range(1, 100):
        step = call(seq[:, :t], rtg[:, :t])[:, 0]
        teacher.append(step[n:])
        seq[:n, t] = step[:n]
        # The old experiment evaluated normalized coordinates directly.
        costs = np.array([p(z.tolist()) for p, z in zip(obj, step[:n])], dtype="f")
        rtg[:n, t] = torch.from_numpy((opt-costs).astype("f"))
    return [p.numpy().astype(float)*sd+mu for p in (direct, seq[:n, 1:], torch.stack(teacher, 1))], latest.stem


def elite_trace(policy, history, objective):
    from optimizer_lab.policy import propose
    from optimizer_lab.search import feedback_search
    points = list(history.copy())
    order = list(range(50))
    trace = []
    captures = []
    handle = policy.weight.register_forward_hook(lambda m, args, out: captures.append((out.tanh()/4)[0, :, 0].tolist()))
    try:
        for i in range(50):
            mem = np.stack([points[j] for j in order])
            z = propose(policy, mem[None])[0]
            val = float(objective(z.tolist()))
            # Reproduce the actual torch ordering even for ties in float32.
            scores = torch.tensor(mem[:, 10]-mem[:, 10].min(), dtype=torch.float32)
            top = scores.argsort()[:10].numpy()
            worst = int(mem[:, 10].argmax())
            w = captures.pop()
            selected = mem[top, :10]
            approx = selected[0]+np.array(w)@(selected-selected[0])
            np.testing.assert_allclose(z, approx, atol=2e-6, rtol=2e-5)
            trace.append(dict(point=[*z, val], weights=w, top=[order[j] for j in top], worst=order[worst]))
            points.append(np.r_[z, val])
            if val < mem[worst, 10]:
                order.pop(worst)
                order.append(50+i)
    finally:
        handle.remove()
    _, best = feedback_search(objective, history[None], lambda x: propose(policy, x), 50)
    np.testing.assert_allclose(best[0], min(points[j][-1] for j in order), atol=1e-9, rtol=1e-10)
    return trace


def collect(gym, data_path):
    from optimizer_lab.evaluate import load_model, forecast, rollout
    from optimizer_lab.policy import EliteTransformer
    policy = EliteTransformer().eval()
    policy.load_state_dict(torch.load(ROOT/"checkpoints/elite.pt", weights_only=True, map_location="cpu"))
    with (ROOT/"results.csv").open() as stream:
        metrics = {(r["algorithm"], int(r["function"]), int(r["instance"]), int(r["run"])): r
                   for r in csv.DictReader(stream)}
    scenes = {}
    for a in ALGOS:
        model, _ = load_model(ROOT/f"checkpoints/{a}.pt")
        for fid in FUNCTIONS:
            ids = select_runs(data_path/a.lower()/f"{a}_{fid}_2/all_results.zip")
            src = np.load(ROOT/f"cache/{a}_{fid}_100.npy", mmap_mode="r")
            samples = np.stack([src[i-1, r-1] for i, r in ids])
            old, checkpoint = archived(gym/f"models/models_problem_{a}_{fid}_50", samples, fid, ids)
            x, truth = samples[:, :50, :10], samples[:, 50:, :10]
            new = [forecast(model, x), rollout(model, x), rollout(model, x, truth)]
            for j, (inst, run) in enumerate(ids):
                objective = ioh.get_problem(fid, inst, 10)
                row = metrics[a, fid, inst, run]
                for pred, key in zip(new, ("direct", "recursive", "teacher")):
                    np.testing.assert_allclose(((pred[j]-truth[j])**2).mean(), float(row["mse_"+key]),
                                               rtol=.003, atol=1e-6)
                trace = elite_trace(policy, samples[j, :50], objective)
                scene = dict(algo=a, fid=fid, instance=inst, run=run, optimum=objective.optimum.y,
                             checkpoint=checkpoint, actual=samples[j].tolist(), elite=trace,
                             old=[p[j].tolist() for p in old], new=[p[j].tolist() for p in new])
                scenes[f"{a}-{fid}-{inst}"] = scene
                print(a, fid, inst, run, flush=True)
    CACHE.write_text(json.dumps(scenes, separators=(",", ":"), allow_nan=False), encoding="utf-8")


def preview(data):
    """Render the opening frame even when an HTML previewer blocks scripts."""
    scene = data["PSO-1-9"]
    real = [p[0] for p in scene["actual"][:60]]
    forecast = real[:1] + [p[0] for p in scene["old"][1][:59]]
    low, high = min(real + forecast), max(real + forecast)

    def line(values, color):
        dots = " ".join(f"{40+i*820/59:.1f},{244-(v-low)*210/(high-low):.1f}"
                        for i, v in enumerate(values))
        return f'<polyline points="{dots}" fill="none" stroke="{color}" stroke-width="3"/>'

    return f'''<p>مختصات اول در ۶۰ نسل اول تابع Sphere · سبز مسیر واقعی و نارنجی پیش‌بینی بازگشتی مدل است.</p>
    <svg viewBox="0 0 900 288" role="img" aria-label="مسیر واقعی و پیش‌بینی مدل" direction="ltr">
    <rect width="900" height="288" fill="#102a38"/>
    <path d="M40 34H860 M40 104H860 M40 174H860 M40 244H860" stroke="#315361"/>
    {line(real, '#53dfbe')}{line(forecast, '#ffac6a')}
    <g fill="#e1eef0" text-anchor="middle" font-size="17">
    <text x="40" y="273">۱</text><text x="443" y="273">۳۰</text><text x="860" y="273">۶۰</text>
    </g></svg>'''


def render():
    template = (ROOT/"demo/template.html").read_text(encoding="utf-8")
    template = template.replace("/*LOGIC*/", (ROOT/"demo/player.js").read_text(encoding="utf-8"))
    raw = CACHE.read_text(encoding="utf-8")
    template = re.sub(r"<!--PREVIEW-->.*?<!--ENDPREVIEW-->", preview(json.loads(raw)), template)
    page = template.replace('id="recordings">{}', 'id="recordings">'+raw)
    (ROOT/"demo.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--gym", type=Path)
    parser.add_argument("--data", type=Path)
    args = parser.parse_args()
    if not args.render:
        if not (args.gym and args.data):
            parser.error("--gym and --data required for recording")
        sys.path[:0] = [str(ROOT), str(ROOT/"legacy/gym")]
        import numpy as np
        import torch
        import ioh
        torch.set_num_threads(2)
        with torch.inference_mode():
            collect(args.gym, args.data)
    if (ROOT/"demo/template.html").exists():
        render()
