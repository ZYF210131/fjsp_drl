"""Test: DRL-S + Local Search on 1005 dataset.

Strategy: run DRL-S (N samples), apply local search to the best K samples.
This combines exploration (sampling) with exploitation (local search).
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

NUM_SAMPLES = 50       # DRL-S sampling budget
LS_TOP_K = 5           # Apply local search to top K sampled schedules
NUM_INS = 100          # Number of test instances
data_path = "./data_test/1005/"
test_files = sorted(os.listdir(data_path), key=lambda x: x[:-4])

env_test_paras = copy.deepcopy(env_paras)
env_test_paras["batch_size"] = 1
memories = PPO_model.Memory()

drl_s_list = []        # DRL-S (best of N samples)
drl_s_ls_list = []     # DRL-S + LS (best after LS on top K)
times = []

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

    # --- Phase 1: DRL-S (N samples) ---
    samples = []  # (makespan, schedules_data) tuples
    for _ in range(NUM_SAMPLES):
        state = env.state; dones = env.done_batch; done = False
        while ~done:
            with torch.no_grad():
                actions = model.policy_old.act(state, memories, dones, flag_sample=True, flag_train=False)
            state, rewards, terminateds, truncateds, _ = env.step(actions)
            dones = terminateds | truncateds; done = dones.all()

        ms = env.makespan_batch.item()
        # Save schedule data for potential LS
        sched_data = {
            'schedules': env.schedules_batch[0].clone(),
            'proc_times': env.proc_times_batch[0].clone(),
        }
        samples.append((ms, sched_data))
        env.reset()

    # Best DRL-S makespan
    drl_s_best = min(s[0] for s in samples)
    drl_s_list.append(drl_s_best)

    # --- Phase 2: Local search on top K ---
    # Sort by makespan, take top K
    samples.sort(key=lambda x: x[0])
    best_after_ls = drl_s_best  # at least as good as DRL-S

    for k in range(min(LS_TOP_K, len(samples))):
        ms, sched = samples[k]
        fsp = FJSPSchedule(sched['schedules'], sched['proc_times'], original_adj,
                          env.num_ope_biases_batch[0], env.end_ope_biases_batch[0], ins_j, ins_m)
        init, final, ns, nr = fsp.local_search(swap_iter=500, reassign_iter=500)
        if final < best_after_ls:
            best_after_ls = final

    drl_s_ls_list.append(best_after_ls)

    memories.clear_memory(); env.close(); del env
    times.append(time_module.time() - t0)

    elapsed = time_module.time() - start
    print(f"  [{i_ins+1}/{NUM_INS}] DRL-S: {drl_s_best:.0f}  +LS(top{LS_TOP_K}): {best_after_ls:.0f}  "
          f"({drl_s_best - best_after_ls:+.0f})  |  {elapsed:.0f}s", flush=True)

total = time_module.time() - start
avg_drls = np.mean(drl_s_list); avg_ls = np.mean(drl_s_ls_list)
print(f"\n=== DRL-S + Local Search on 1005 ({NUM_INS} instances) ===")
print(f"Time: {total:.0f}s  |  Avg/ins: {np.mean(times):.1f}s")
print(f"\nDRL-S ({NUM_SAMPLES} samp):")
print(f"  Avg: {avg_drls:.2f}  Std: {np.std(drl_s_list):.2f}  Min: {np.min(drl_s_list):.0f}  Max: {np.max(drl_s_list):.0f}  Median: {np.median(drl_s_list):.0f}")
print(f"\nDRL-S + LS (top {LS_TOP_K}):")
print(f"  Avg: {avg_ls:.2f}  Std: {np.std(drl_s_ls_list):.2f}  Min: {np.min(drl_s_ls_list):.0f}  Max: {np.max(drl_s_ls_list):.0f}  Median: {np.median(drl_s_ls_list):.0f}")
print(f"\nImprovement: {avg_drls - avg_ls:+.2f}  ({100*(avg_drls - avg_ls)/avg_drls:.1f}%)")

print(f"\n=== vs All Baselines ===")
print(f"  Paper DRL-G:         111.67")
print(f"  V4 DRL-G:            112.06")
print(f"  V4 DRL-S (50 samp):  106.33")
print(f"  V4 DRL-G + LS:       102.05 (100 ins)")
print(f"  V4 DRL-S + LS:       {avg_ls:.2f}")

out_dir = "./save/train_20260427_150245"
pd.DataFrame({
    "file_name": test_files[:NUM_INS],
    "drl_s": drl_s_list,
    "drl_s_ls": drl_s_ls_list,
    "improvement": np.array(drl_s_list) - np.array(drl_s_ls_list),
}).to_csv(f"{out_dir}/test_1005_drls_ls.csv", index=False)
print(f"\nSaved to {out_dir}/test_1005_drls_ls.csv")