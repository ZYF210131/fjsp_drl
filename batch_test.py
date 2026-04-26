"""Batch test: run all pre-trained models on all test datasets."""
import copy
import json
import os
import time as time_module
import gymnasium
import pandas as pd
import torch
import numpy as np

import PPO_model
from env.load_data import nums_detec


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True


def schedule(env, model, memories):
    state = env.state
    dones = env.done_batch
    done = False
    last_time = time_module.time()
    while ~done:
        with torch.no_grad():
            actions = model.policy_old.act(state, memories, dones, flag_sample=False, flag_train=False)
        obs, rewards, terminated, truncated, info = env.step(actions)
        dones = terminated | truncated
        done = dones.all()
    spend_time = time_module.time() - last_time
    gantt_result = env.validate_gantt()[0]
    if not gantt_result:
        print("Scheduling Error!")
    return copy.deepcopy(env.makespan_batch), spend_time


# Dataset -> best matching model
DATASET_MODEL_MAP = {
    "1005": "save_10_5.pt",
    "1510": "save_15_10.pt",
    "2005": "save_20_5.pt",
    "2010": "save_20_10.pt",
    "3010": "save_20_10.pt",
    "4010": "save_20_10.pt",
    "Public": "save_20_10.pt",
}

MODEL_DIR = "./results"
NUM_AVERAGE = 10  # DRL-G: average over 10 runs per instance


def main():
    setup_seed(2024)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == 'cuda':
        torch.cuda.set_device(device)
        torch.set_default_tensor_type('torch.cuda.FloatTensor')
    else:
        torch.set_default_tensor_type('torch.FloatTensor')
    print(f"PyTorch device: {device.type}")

    with open("./config.json", 'r') as f:
        config = json.load(f)

    env_paras = config["env_paras"]
    model_paras = config["model_paras"]
    train_paras = config["train_paras"]
    env_paras["device"] = device
    model_paras["device"] = device
    model_paras["actor_in_dim"] = model_paras["out_size_ma"] * 2 + model_paras["out_size_ope"] * 2
    model_paras["critic_in_dim"] = model_paras["out_size_ma"] + model_paras["out_size_ope"]

    str_time = time_module.strftime("%Y%m%d_%H%M%S", time_module.localtime(time_module.time()))
    save_root = f'./save/batch_test_{str_time}'
    os.makedirs(save_root, exist_ok=True)

    summary_rows = []
    memories = PPO_model.Memory()

    for dataset, model_name in DATASET_MODEL_MAP.items():
        model_path = os.path.join(MODEL_DIR, model_name)
        if not os.path.exists(model_path):
            print(f"Model {model_path} not found, skipping {dataset}")
            continue

        print(f"\n{'='*60}")
        print(f"Dataset: {dataset}  |  Model: {model_name}")
        print(f"{'='*60}")

        # Load model
        model = PPO_model.PPO(model_paras, train_paras)
        if device.type == 'cuda':
            checkpoint = torch.load(model_path)
        else:
            checkpoint = torch.load(model_path, map_location='cpu')
        model.policy.load_state_dict(checkpoint)
        model.policy_old.load_state_dict(checkpoint)
        print(f"Loaded checkpoint: {model_path}")

        # Load test files
        data_path = f"./data_test/{dataset}/"
        test_files = sorted(os.listdir(data_path), key=lambda x: x[:-4])
        num_ins = min(100, len(test_files))

        # Setup test environment params
        env_test_paras = copy.deepcopy(env_paras)
        env_test_paras["batch_size"] = 1  # DRL-G mode

        makespans = []
        times = []
        envs = []

        start_time = time_module.time()
        for i_ins in range(num_ins):
            test_file = data_path + test_files[i_ins]
            with open(test_file) as f:
                line = f.readlines()
                ins_num_jobs, ins_num_mas, _ = nums_detec(line)
            env_test_paras["num_jobs"] = ins_num_jobs
            env_test_paras["num_mas"] = ins_num_mas

            # Create env
            if i_ins < len(envs):
                env = envs[i_ins]
            else:
                env = gymnasium.make('fjsp-v0', case=[test_file], env_paras=env_test_paras, data_source='file')
                env = env.unwrapped
                envs.append(copy.deepcopy(env))

            # DRL-G: average over multiple runs
            makespan_runs = []
            time_runs = []
            for _ in range(NUM_AVERAGE):
                m, t = schedule(env, model, memories)
                makespan_runs.append(m)
                time_runs.append(t)
                env.reset()

            avg_m = torch.mean(torch.tensor(makespan_runs, dtype=torch.float))
            avg_t = torch.mean(torch.tensor(time_runs, dtype=torch.float))
            makespans.append(avg_m.item())
            times.append(avg_t.item())

            if (i_ins + 1) % 20 == 0:
                elapsed = time_module.time() - start_time
                print(f"  [{i_ins+1}/{num_ins}] elapsed: {elapsed:.1f}s")

        total_time = time_module.time() - start_time

        # Save per-dataset results
        clean_makespans = [m.item() if hasattr(m, 'item') else m for m in makespans]
        result_df = pd.DataFrame({
            "file_name": test_files[:len(clean_makespans)],
            "makespan": clean_makespans,
            "time_s": times
        })
        csv_path = os.path.join(save_root, f"{dataset}_{model_name.replace('.pt','')}.csv")
        result_df.to_csv(csv_path, index=False)
        print(f"Saved: {csv_path}")

        avg_makespan = np.mean(clean_makespans)
        summary_rows.append({
            "dataset": dataset,
            "model": model_name,
            "avg_makespan": round(avg_makespan, 2),
            "total_time_s": round(total_time, 1)
        })
        print(f"Dataset {dataset}: avg_makespan = {avg_makespan:.2f}, total_time = {total_time:.1f}s")

        # Clean up to free memory
        del model
        del envs[:]
        memories.clear_memory()
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    # Save summary
    summary_df = pd.DataFrame(summary_rows)
    summary_path = os.path.join(save_root, "summary.csv")
    summary_df.to_csv(summary_path, index=False)
    print(f"\n{'='*60}")
    print("Summary:")
    print(summary_df.to_string(index=False))
    print(f"\nResults saved to: {save_root}")


if __name__ == '__main__':
    main()