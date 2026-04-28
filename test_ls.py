"""Test: DRL-G + Local Search on 1005 dataset — fast version (1 run per instance)."""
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

data_path = "./data_test/1005/"
test_files = sorted(os.listdir(data_path), key=lambda x: x[:-4])
num_ins = 100
env_test_paras = copy.deepcopy(env_paras)
env_test_paras["batch_size"] = 1
memories = PPO_model.Memory()

drl_list, ls_list, n_swaps, n_reassigns = [], [], [], []
start = time_module.time()

for i_ins in range(num_ins):
    test_file = data_path + test_files[i_ins]
    with open(test_file) as f:
        ins_j, ins_m, _ = nums_detec(f.readlines())
    env_test_paras["num_jobs"] = ins_j; env_test_paras["num_mas"] = ins_m
    env = gymnasium.make('fjsp-v0', case=[test_file], env_paras=env_test_paras, data_source='file')
    env = env.unwrapped
    original_adj = env.old_ope_ma_adj_batch[0].clone()

    # DRL-G
    state = env.state; dones = env.done_batch; done = False
    while ~done:
        with torch.no_grad():
            actions = model.policy_old.act(state, memories, dones, flag_sample=False, flag_train=False)
        state, rewards, terminateds, truncateds, _ = env.step(actions)
        dones = terminateds | truncateds; done = dones.all()
    drl_ms = env.makespan_batch.item()
    drl_list.append(drl_ms)

    # Local search
    fsp = FJSPSchedule(env.schedules_batch[0], env.proc_times_batch[0], original_adj,
                      env.num_ope_biases_batch[0], env.end_ope_biases_batch[0], ins_j, ins_m)
    init, final, ns, nr = fsp.local_search(swap_iter=500, reassign_iter=500)
    ls_list.append(final); n_swaps.append(ns); n_reassigns.append(nr)

    memories.clear_memory(); env.close(); del env

    if (i_ins + 1) % 20 == 0:
        elapsed = time_module.time() - start
        print(f"  [{i_ins+1}/100] DRL-G: {np.mean(drl_list):.1f}  +LS: {np.mean(ls_list):.1f}  "
              f"improve: {np.mean(drl_list)-np.mean(ls_list):.1f}  |  {elapsed:.0f}s", flush=True)

total = time_module.time() - start
avg_drl = np.mean(drl_list); avg_ls = np.mean(ls_list)
print(f"\n=== DRL-G + Local Search on 1005 ({num_ins} instances, 1 run each) ===")
print(f"Time: {total:.0f}s")
print(f"\nDRL-G:")
print(f"  Avg: {avg_drl:.2f}  Std: {np.std(drl_list):.2f}  Min: {np.min(drl_list):.0f}  Max: {np.max(drl_list):.0f}  Median: {np.median(drl_list):.0f}")
print(f"\nDRL-G + Local Search:")
print(f"  Avg: {avg_ls:.2f}  Std: {np.std(ls_list):.2f}  Min: {np.min(ls_list):.0f}  Max: {np.max(ls_list):.0f}  Median: {np.median(ls_list):.0f}")
print(f"\nImprovement: {avg_drl - avg_ls:+.2f}  ({100*(avg_drl - avg_ls)/avg_drl:.1f}%)")
print(f"Avg swaps/instance: {np.mean(n_swaps):.1f}  |  Avg reassigns/instance: {np.mean(n_reassigns):.1f}")

# Compare with baseline
print(f"\n=== vs Baselines ===")
print(f"  Paper DRL-G baseline: 111.67")
print(f"  V4 DRL-G:             {avg_drl:.2f}")
print(f"  V4 DRL-G + LS:        {avg_ls:.2f}")
print(f"  V4 DRL-S (50 samp):   106.33")
print(f"  LS vs baseline:       {111.67 - avg_ls:+.2f}")

out_dir = "./save/train_20260427_150245"
pd.DataFrame({
    "file_name": test_files[:num_ins],
    "drl_g": drl_list,
    "drl_g_ls": ls_list,
    "improvement": np.array(drl_list) - np.array(ls_list),
}).to_csv(f"{out_dir}/test_1005_ls.csv", index=False)
print(f"\nSaved to {out_dir}/test_1005_ls.csv")