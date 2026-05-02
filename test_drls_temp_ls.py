"""Test: DRL-S + Temperature Sampling + Local Search on 1005 dataset.

Adds temperature-guided sampling to DRL-S:
  - Low T (< 1.0): sharper distribution, closer to greedy (exploitation)
  - High T (> 1.0): flatter distribution, more diverse (exploration)
  - Multiple temperatures enable covering different exploration regimes
"""

import copy, json, os, time as time_module
import gymnasium, torch, numpy as np, pandas as pd
import PPO_model
from env.load_data import nums_detec
from local_search import FJSPSchedule

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
if device.type == 'cuda':
    torch.cuda.set_device(device)
    torch.set_default_tensor_type('torch.cuda.FloatTensor')
else:
    torch.set_default_tensor_type('torch.FloatTensor')
print(f"Device: {device.type}", flush=True)

with open("./config.json") as f:
    config = json.load(f)
env_paras = config["env_paras"]; model_paras = config["model_paras"]; train_paras = config["train_paras"]
env_paras["device"] = device; model_paras["device"] = device
model_paras["actor_in_dim"] = model_paras["out_size_ma"] * 2 + model_paras["out_size_ope"] * 2
model_paras["critic_in_dim"] = model_paras["out_size_ma"] + model_paras["out_size_ope"]

model_path = "./save/train_20260427_150245/save_best_10_5_680.pt"
model = PPO_model.PPO(model_paras, train_paras)
checkpoint = torch.load(model_path, map_location=device)
model.policy.load_state_dict(checkpoint); model.policy_old.load_state_dict(checkpoint)
print(f"Loaded: {model_path}", flush=True)

# Temperature settings
TEMPERATURES = [0.3, 0.7, 1.0, 2.0, 5.0]  # exploitation → exploration
SAMPLES_PER_TEMP = 10                        # DRL-S samples per temperature
NUM_INS = 100
LS_TOP_K = 5                                 # Apply LS to top K across all temps

data_path = "./data_test/1005/"
test_files = sorted(os.listdir(data_path), key=lambda x: x[:-4])

env_test_paras = copy.deepcopy(env_paras)
env_test_paras["batch_size"] = 1
memories = PPO_model.Memory()

drl_s_list = []        # DRL-S best (T=1.0 only, for fair comparison)
drl_temp_list = []     # DRL-S best across all temperatures
drl_temp_ls_list = []  # Best after temperature sampling + LS
times = []

total_samples = len(TEMPERATURES) * SAMPLES_PER_TEMP
print(f"Total samples per instance: {total_samples} ({len(TEMPERATURES)} temps × {SAMPLES_PER_TEMP} samples)", flush=True)
print(f"LS top-K: {LS_TOP_K}\n", flush=True)

start = time_module.time()
for i_ins in range(NUM_INS):
    t0 = time_module.time()
    test_file = data_path + test_files[i_ins]
    with open(test_file) as f:
        ins_j, ins_m, _ = nums_detec(f.readlines())
    env_test_paras["num_jobs"] = ins_j; env_test_paras["num_mas"] = ins_m
    env = gymnasium.make('fjsp-v0', case=[test_file], env_paras=env_test_paras, data_source='file')
    env = env.unwrapped
    original_adj = env.old_ope_ma_adj_batch[0].clone()

    samples = []  # (makespan, schedules_data, temperature) tuples

    # DRL-S with multiple temperatures
    for T in TEMPERATURES:
        for _ in range(SAMPLES_PER_TEMP):
            state = env.state; dones = env.done_batch; done = False
            while ~done:
                with torch.no_grad():
                    actions = model.policy_old.act(state, memories, dones,
                                                   flag_sample=True, flag_train=False,
                                                   temperature=T)
                state, rewards, terminateds, truncateds, _ = env.step(actions)
                dones = terminateds | truncateds; done = dones.all()

            ms = env.makespan_batch.item()
            sched_data = {
                'schedules': env.schedules_batch[0].clone(),
                'proc_times': env.proc_times_batch[0].clone(),
            }
            samples.append((ms, sched_data, T))
            env.reset()
            memories.clear_memory()

    # DRL-S baseline: best with T=1.0 only
    t1_samples = [s for s in samples if s[2] == 1.0]
    drl_s_best = min(s[0] for s in t1_samples)
    drl_s_list.append(drl_s_best)

    # Temperature-enhanced: best across all temperatures
    temp_best = min(s[0] for s in samples)
    drl_temp_list.append(temp_best)

    # Local search on top K
    samples.sort(key=lambda x: x[0])
    best_after_ls = temp_best

    for k in range(min(LS_TOP_K, len(samples))):
        ms, sched, T_used = samples[k]
        fsp = FJSPSchedule(sched['schedules'], sched['proc_times'], original_adj,
                          env.num_ope_biases_batch[0], env.end_ope_biases_batch[0], ins_j, ins_m)
        init, final, ns, nr = fsp.local_search(swap_iter=500, reassign_iter=500)
        if final < best_after_ls:
            best_after_ls = final

    drl_temp_ls_list.append(best_after_ls)

    env.close(); del env
    times.append(time_module.time() - t0)

    elapsed = time_module.time() - start
    if (i_ins + 1) % 10 == 0:
        print(f"  [{i_ins+1:>3}/{NUM_INS}] DRL-S: {np.mean(drl_s_list):.1f}  "
              f"+Temp: {np.mean(drl_temp_list):.1f}  +Temp+LS: {np.mean(drl_temp_ls_list):.1f}  "
              f"|  {elapsed:.0f}s", flush=True)

total = time_module.time() - start
avg_drls = np.mean(drl_s_list)
avg_temp = np.mean(drl_temp_list)
avg_temp_ls = np.mean(drl_temp_ls_list)

print(f"\n{'='*60}")
print(f"  DRL-S + Temperature Sampling + Local Search on 1005")
print(f"  ({NUM_INS} instances, {total_samples} DRL-S samples/ins, LS on top {LS_TOP_K})")
print(f"{'='*60}")
print(f"  Total time: {total:.0f}s  |  Avg/ins: {np.mean(times):.1f}s")
print(f"\n  DRL-S (T=1.0):")
print(f"    Avg: {avg_drls:.2f}  Std: {np.std(drl_s_list):.2f}")
print(f"\n  DRL-S + Temp ({len(TEMPERATURES)} temps):")
print(f"    Avg: {avg_temp:.2f}  Std: {np.std(drl_temp_list):.2f}")
print(f"    vs DRL-S: {avg_drls - avg_temp:+.2f}  ({100*(avg_drls-avg_temp)/avg_drls:.1f}%)")
print(f"\n  DRL-S + Temp + LS:")
print(f"    Avg: {avg_temp_ls:.2f}  Std: {np.std(drl_temp_ls_list):.2f}")
print(f"    vs DRL-S:          {avg_drls - avg_temp_ls:+.2f}  ({100*(avg_drls-avg_temp_ls)/avg_drls:.1f}%)")
print(f"    vs DRL-S + Temp:   {avg_temp - avg_temp_ls:+.2f}  ({100*(avg_temp-avg_temp_ls)/avg_temp:.1f}%)")

print(f"\n{'='*60}")
print(f"  Full Comparison")
print(f"{'='*60}")
print(f"  Paper DRL-G:         111.67")
print(f"  DRL-G + LS:          102.05")
print(f"  DRL-S (T=1.0):       {avg_drls:.2f}")
print(f"  DRL-S + Temp:        {avg_temp:.2f}")
print(f"  DRL-S + Temp + LS:   {avg_temp_ls:.2f}")

# Per-temperature breakdown
print(f"\n{'='*60}")
print(f"  Per-Temperature Breakdown")
print(f"{'='*60}")
from collections import defaultdict
temp_wins = defaultdict(int)
for s in samples:
    temp_wins[s[2]] += 1
for T in TEMPERATURES:
    t_samples = [s[0] for s in samples if s[2] == T]
    if t_samples:
        best_idx = np.argmin(t_samples)
        print(f"  T={T:.1f}: avg={np.mean(t_samples):.2f}  min={np.min(t_samples):.1f}  "
              f"max={np.max(t_samples):.1f}")

out_dir = "./save/train_20260427_150245"
pd.DataFrame({
    "file_name": test_files[:NUM_INS],
    "drl_s": drl_s_list,
    "drl_temp": drl_temp_list,
    "drl_temp_ls": drl_temp_ls_list,
    "improvement_temp": np.array(drl_s_list) - np.array(drl_temp_list),
    "improvement_temp_ls": np.array(drl_s_list) - np.array(drl_temp_ls_list),
}).to_csv(f"{out_dir}/test_1005_temp_ls.csv", index=False)
print(f"\nSaved to {out_dir}/test_1005_temp_ls.csv")
