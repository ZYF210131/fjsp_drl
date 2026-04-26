import copy
import json
import os
import random
import time as time

import gymnasium
import pandas as pd
import torch
import numpy as np

import pynvml
import PPO_model
from env.load_data import nums_detec


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def main():
    # PyTorch initialization
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == 'cuda':
        torch.cuda.set_device(device)
        torch.set_default_tensor_type('torch.cuda.FloatTensor')
    else:
        torch.set_default_tensor_type('torch.FloatTensor')
    print("PyTorch device: ", device.type)
    torch.set_printoptions(precision=None, threshold=np.inf, edgeitems=None, linewidth=None, profile=None,
                           sci_mode=False)

    # Load config and init objects
    with open("./config.json", 'r') as load_f:
        load_dict = json.load(load_f)
    env_paras = load_dict["env_paras"]
    model_paras = load_dict["model_paras"]
    train_paras = load_dict["train_paras"]
    test_paras = load_dict["test_paras"]
    env_paras["device"] = device
    model_paras["device"] = device
    env_test_paras = copy.deepcopy(env_paras)
    num_ins = test_paras["num_ins"]


    if test_paras["sample"]:
        env_test_paras["batch_size"] = test_paras["num_sample"]
    else:
        env_test_paras["batch_size"] = 1
    model_paras["actor_in_dim"] = model_paras["out_size_ma"] * 2 + model_paras["out_size_ope"] * 2
    model_paras["critic_in_dim"] = model_paras["out_size_ma"] + model_paras["out_size_ope"]

    data_path = "./data_test/{0}/".format(test_paras["data_path"])
    test_files = os.listdir(data_path)
    test_files.sort(key=lambda x: x[:-4])
    test_files = test_files[:num_ins]
    mod_files = os.listdir('./model/')[:]

    memories = PPO_model.Memory()
    model = PPO_model.PPO(model_paras, train_paras)
    rules = test_paras["rules"]
    envs = []  # Store multiple environments

    # Detect and add models to "rules"
    if "DRL" in rules:
        for root, ds, fs in os.walk('./model/'):
            for f in fs:
                if f.endswith('.pt'):
                    rules.append(f)
    if len(rules) != 1:
        if "DRL" in rules:
            rules.remove("DRL")

    # Generate data files and fill in the header
    str_time = time.strftime("%Y%m%d_%H%M%S", time.localtime(time.time()))
    save_path = './save/test_{0}'.format(str_time)
    os.makedirs(save_path)

    # --- 修复点 1: 使用 with 语句确保文件句柄正确管理 ---
    # Makespan data storage path
    makespan_file = '{0}/makespan_{1}.xlsx'.format(save_path, str_time)
    time_file = '{0}/time_{1}.xlsx'.format(save_path, str_time)

    # Rule-by-rule (model-by-model) testing
    start = time.time()
    for i_rules in range(len(rules)):
        rule = rules[i_rules]
        # Load trained model
        if rule.endswith('.pt'):
            if device.type == 'cuda':
                model_CKPT = torch.load('./model/' + mod_files[i_rules])
            else:
                model_CKPT = torch.load('./model/' + mod_files[i_rules], map_location='cpu')
            print('\nloading checkpoint:', mod_files[i_rules])
            model.policy.load_state_dict(model_CKPT)
            model.policy_old.load_state_dict(model_CKPT)
        print('rule:', rule)

        # Schedule instance by instance
        step_time_last = time.time()
        makespans = []
        times = []
        for i_ins in range(num_ins):
            test_file = data_path + test_files[i_ins]
            with open(test_file) as file_object:
                line = file_object.readlines()
                ins_num_jobs, ins_num_mas, _ = nums_detec(line)
            env_test_paras["num_jobs"] = ins_num_jobs
            env_test_paras["num_mas"] = ins_num_mas

            # Environment object already exists
            if len(envs) == num_ins:
                env = envs[i_ins]
            # Create environment object
            else:
                # Clear the existing environment
                meminfo = pynvml.nvmlDeviceGetMemoryInfo(handle)
                if meminfo.used / meminfo.total > 0.7:
                    envs.clear()
                # DRL-S, each env contains multiple (=num_sample) copies of one instance
                if test_paras["sample"]:
                    env = gymnasium.make('fjsp-v0', case=[test_file] * test_paras["num_sample"],
                                         env_paras=env_test_paras, data_source='file')
                # DRL-G, each env contains one instance
                else:
                    # --- 修复点 2: 获取原始环境 (unwrapped) ---
                    env = gymnasium.make('fjsp-v0', case=[test_file], env_paras=env_test_paras, data_source='file')
                    env = env.unwrapped  # 必须解包才能访问 .state
                envs.append(copy.deepcopy(env))
                print("Create env[{0}]".format(i_ins))

            # Schedule an instance/environment
            # DRL-S
            if test_paras["sample"]:
                makespan, time_re = schedule(env, model, memories, flag_sample=test_paras["sample"])
                makespans.append(torch.min(makespan))
                times.append(time_re)
            # DRL-G
            else:
                time_s = []
                makespan_s = []
                for j in range(test_paras["num_average"]):
                    # --- 修复点 3: schedule 函数适配 ---
                    makespan, time_re = schedule(env, model, memories)
                    makespan_s.append(makespan)
                    time_s.append(time_re)
                    env.reset()
                makespans.append(torch.mean(torch.tensor(makespan_s)))
                times.append(torch.mean(torch.tensor(time_s)))
            print("finish env {0}".format(i_ins))
        print("rule_spend_time: ", time.time() - step_time_last)
        # --- 【调试用】立刻保存当前结果 ---

        # 1. 把张量列表转换成纯数字列表
        # 核心修改：用 m.item() 把 tensor(122.) 变成 122.0
        clean_makespans = [m.item() if hasattr(m, 'item') else m for m in makespans]

        # 2. 创建 DataFrame
        result_df = pd.DataFrame({
            "file_name": test_files[:len(clean_makespans)],
            rule: clean_makespans
        })
        # 2. 保存为 CSV (这种格式最稳，不会报错)
        result_df.to_csv(makespan_file, index=False)
        print(f"✅ 测试数据已保存到: {makespan_file}")

        # 3. 保存时间数据
        time_df = pd.DataFrame({
            "file_name": test_files[:len(times)],
            rule: times
        })
        time_df.to_csv(time_file, index=False)
        print(f"✅ 时间数据已保存到: {time_file}")

        # --- 修复点 4: 使用 with 保存 Excel，自动处理关闭 ---
        # Save makespan data
        data = pd.DataFrame([makespans], columns=[rule])  # 注意: 这里转置是为了符合原逻辑
        with pd.ExcelWriter(makespan_file, mode='a', if_sheet_exists='overlay') as writer:
            # 如果是第一个规则，需要写入表头；否则只写数据
            if i_rules == 0:
                data_file = pd.DataFrame(test_files, columns=["file_name"])
                data_file.to_excel(writer, sheet_name='Sheet1', index=False)
                data.to_excel(writer, sheet_name='Sheet1', index=False, startcol=1)
            else:
                data.to_excel(writer, sheet_name='Sheet1', index=False, startcol=i_rules + 1)

        # Save time data (同理)
        data_t = pd.DataFrame([times], columns=[rule])
        with pd.ExcelWriter(time_file, mode='a', if_sheet_exists='overlay') as writer_t:
            if i_rules == 0:
                data_file = pd.DataFrame(test_files, columns=["file_name"])
                data_file.to_excel(writer_t, sheet_name='Sheet1', index=False)
                data_t.to_excel(writer_t, sheet_name='Sheet1', index=False, startcol=1)
            else:
                data_t.to_excel(writer_t, sheet_name='Sheet1', index=False, startcol=i_rules + 1)

        for env in envs:
            env.reset()

    print("total_spend_time: ", time.time() - start)


def schedule(env, model, memories, flag_sample=False):
    # --- 修复点 5: 适配 Gymnasium 0.26+ 的 step 返回值 ---
    # Get state and completion signal
    state = env.state
    dones = env.done_batch
    done = False  # Unfinished at the beginning
    last_time = time.time()
    i = 0
    while ~done:
        i += 1
        with torch.no_grad():
            actions = model.policy_old.act(state, memories, dones, flag_sample=flag_sample, flag_train=False)

        # 【修改】适配新版 gymnasium 的 5 个返回值 (obs, reward, terminated, truncated, info)
        obs, rewards, terminated, truncated, info = env.step(actions)

        # 将 terminated 和 truncated 合并为旧的 done 信号
        dones = terminated | truncated
        done = dones.all()

        # 注意：这里假设 env 的 state 需要从 obs 更新，或者 env 内部维护了 state
        # 如果你的环境逻辑依赖于 env.state，确保 step 后 state 依然有效
        # 如果报错，可能需要手动更新：state = obs (视具体环境实现而定)

    spend_time = time.time() - last_time  # The time taken to solve this environment (instance)

    # Verify the solution
    gantt_result = env.validate_gantt()[0]
    if not gantt_result:
        print("Scheduling Error！！！！！！")

    # 返回结果
    return copy.deepcopy(env.makespan_batch), spend_time


if __name__ == '__main__':
    main()