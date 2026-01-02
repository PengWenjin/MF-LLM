import os, json, inspect, random, asyncio, re, pandas as pd, torch, numpy as np
from datetime import datetime
from transformers import AutoTokenizer, AutoModelForCausalLM
from mf_llm.mean_field_utils import calculate_log_probs, calculate_mean_field, build_state, build_prompt
from mf_llm.utils.rag_dynamic import DynamicRAGStore, now_ts  # 动态检索组件
# 固定随机种子与设备
seed_num = 46
random.seed(seed_num)
np.random.seed(seed_num)
torch.manual_seed(seed_num)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# 指定可见 GPU
os.environ['CUDA_VISIBLE_DEVICES'] = "1"

import aiohttp

async def async_call_single(i, prompt, model_name, api_base, temperature, top_p, max_tokens):
    """
    异步调用单条 vLLM / OpenAI 兼容接口，返回序号和生成结果。
    """
    url = f"{api_base}/chat/completions"
    headers = {"Authorization": f"Bearer EMPTY"}
    payload = {
        "model": model_name,
        "messages": [
            # 为了让思考过程更短，前置一个指令
            {"role": "user", "content": "要求思考过程简短。" + prompt},
            # 提示模型用 <think> 包裹思考（便于后处理去除）
            {"role": "assistant", "content": "<think>\n</think>\n\n"}
        ],
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens
    }
    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(url, json=payload, headers=headers) as resp:
                data = await resp.json()
                content = data['choices'][0]['message']['content']
                # 去掉 <think> ... </think> 片段，并仅取首行作为输出
                cleaned = re.sub(r'<think>.*?</think>\s*', '', content, flags=re.DOTALL).strip().split('\n')[0]
                return i, cleaned
    except Exception:
        # 保底：接口异常时返回占位内容
        return i, "（OpenAI API 调用失败）"

async def async_generate_with_vllm(batch_prompts, temperature, top_p, max_tokens,
                                   model_name="deepseek-chat", api_base="http://172.18.129.58:23369/v1"):
    """
    并行异步生成一个 batch 的回复，保证顺序与输入一致。
    """
    tasks = [async_call_single(i, prompt, model_name, api_base, temperature, top_p, max_tokens)
             for i, prompt in enumerate(batch_prompts)]
    results = await asyncio.gather(*tasks)
    results.sort()  # 按索引排序以恢复原顺序
    return [r[1] for r in results]

def run_simulation(
        tweets,
        comment_n,
        tokenizer,
        a_model,
        mf_model,
        batch_size=8,
        alg="mf",
        model_type='1.5B',
        generate_true=True,
        simulation_start=2,
        leaders_lookup=None,
        evidence_cache=None,
        risk_lookup=None,
        default_risk=0.5,
        state_config=None):
    """
    主模拟流程：
    - 读取微博评论，构建代理及状态
    - 可选地用 mean field 迭代更新
    - 支持本地模型 / OpenAI / DeepSeek / vLLM 异步调用
    - 支持动态检索（DynamicRAGStore）
    """
    # 映射与配置的默认值
    leaders_lookup = leaders_lookup or {}
    evidence_cache = evidence_cache or {}
    risk_lookup = risk_lookup or {}
    state_config = state_config or {}

    # 根据 build_state 的签名，判断是否支持扩展字段
    build_state_params = inspect.signature(build_state).parameters
    supports_extended_state = all(
        key in build_state_params
        for key in ("leader_profile", "evidence_pack", "risk_score", "config")
    )

    def build_state_adapter(agent, evidence_pack=None):
        """
        适配器：若 build_state 支持扩展字段，则传入画像/证据/风险/配置。
        """
        if supports_extended_state:
            return build_state(
                agent,
                leader_profile=leaders_lookup.get(agent['uid']),
                evidence_pack=evidence_pack,
                risk_score=risk_lookup.get(agent['uid'], default_risk),
                config=state_config,
            )
        return build_state(agent)

    # 主题与评论采样
    topic = tweets[0]['text']
    sorted_tweets = sorted(tweets[1:], key=lambda x: x.get('t', 0))
    comment_n = min(len(sorted_tweets), comment_n)
    sampled_indices = list(range(comment_n))

    # 构造代理列表（带基础画像/交互特征）
    agents = []
    for idx in sampled_indices:
        tw = sorted_tweets[idx]
        agents.append({
            'uid': tw['uid'],
            'text': tw['text'] if tw['text'] else "转发微博" + tw.get('original_text', ''),
            'user_description': tw.get('user_description', "未知"),
            'friends_count': tw.get('friends_count', 0),
            'followers_count': tw.get('followers_count', 0),
            'hot_count': tw.get('reposts_count', 0) + tw.get('attitudes_count', 0) + tw.get('comments_count', 0),
            'fans_count': tw.get('followers_count', 0) + tw.get('bi_followers_count', 0),
            'user_location': tw.get('user_location', ''),
            'verified': tw.get('verified', False),
            'verified_type': tw.get('verified_type', -1),
            'gender': tw.get('gender', 'm'),
            'reposts_count': tw.get('reposts_count', 0),
            'comments_count': tw.get('comments_count', 0),
            'attitudes_count': tw.get('attitudes_count', 0),
            'original_index': idx
        })

    results = []
    total_steps = (len(agents) + batch_size - 1) // batch_size
    # mean_field 序列：初始为空字符串
    mean_field = ['']
    # mean field 误差项（占位）
    mf_loss = torch.tensor([0.], device=device)

    # 动态检索库：用真实评论种子初始化
    rag_store = DynamicRAGStore(recency_h=12.0)
    seed_docs = []
    for tw in sorted_tweets[:comment_n]:
        seed_docs.append({
            "id": tw.get("id"),
            "text": tw.get("text") or tw.get("original_text") or "",
            "topic": "weibo",
            "timestamp": float(tw.get("t", now_ts())),
            "author": str(tw.get("uid")),
            # 简单根据粉丝数构建可信度
            "src_cred": min(1.0, 0.2 + 0.8 * (tw.get("followers_count", 0) / 1e6)),
            "risk": 0.05,
            "hot": tw.get('reposts_count', 0) + tw.get('attitudes_count', 0) + tw.get('comments_count', 0),
            "meta": {"parent": tw.get("parent")}
        })
    rag_store.add_batch(seed_docs)

    # 根据 model_type 选择客户端（API / 本地）
    if "gpt" in model_type:
        from openai import OpenAI
        client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    elif "ds" in model_type:
        from openai import OpenAI
        client = OpenAI(api_key="sk-XXX", base_url="https://api.deepseek.com")
    elif "DeepSeek" in model_type:
        from openai import OpenAI
        client = OpenAI(api_key="EMPTY", base_url="http://172.18.129.58:23369/v1")
    else:
        client = None

    for step in range(total_steps):
        # 当前批次的切片
        start_idx = step * batch_size
        end_idx = min(start_idx + batch_size, len(agents))
        batch_agents_list = agents[start_idx:end_idx]
        batch_agents = pd.DataFrame(batch_agents_list)

        # 构造“最新热门评论”上下文（hot / pre 分支）
        latest_hot_comment_texts = ['暂无最新热门评论'] * len(batch_agents_list)
        if 'hot' in alg:
            # 取最近若干生成/真实评论，按粉丝数排序选 top5
            relevant_results = results[max(len(results) - 30, 0):]
            top_hot_comments = sorted(
                relevant_results,
                key=lambda x: x.get('fans_count', 0),
                reverse=True
            )[:5]
            if top_hot_comments:
                all_hot_comment = "当前最热门的评论如下："
                is_before_simulation = start_idx < simulation_start
                label = 'real_comment' if is_before_simulation else 'generated_comment'
                for i, comment in enumerate(top_hot_comments):
                    all_hot_comment += f"第{i+1}位网友评论：{comment[label]}。\n"
                latest_hot_comment_texts = [all_hot_comment] * len(batch_agents_list)
        elif 'pre' in alg:
            # 取最近若干条作为“最新”提示
            relevant_results = results[max(len(results) - 5, 0):]
            if relevant_results:
                all_hot_comment = "最新的网友评论如下："
                is_before_simulation = start_idx < simulation_start
                label = 'real_comment' if is_before_simulation else 'generated_comment'
                for i, comment in enumerate(relevant_results):
                    all_hot_comment += f"第{i+1}位网友评论：{comment[label]}。\n"
                latest_hot_comment_texts = [all_hot_comment] * len(batch_agents_list)

        # 动态检索：为每个代理检索相关证据
        evidences = []
        for ag in batch_agents_list:
            # 查询包含当前文本 + 上一轮 mean_field
            q = f"{ag['text']} {mean_field[-1]}"
            ev = rag_store.retrieve(query=q, topk=6, topic="weibo", now=now_ts())
            evidences.append(ev)

        # 构建状态，若 build_state 支持扩展则带入证据/画像
        batch_states = [build_state_adapter(agent, evidence_pack=ev) for agent, ev in zip(batch_agents_list, evidences)]
        # 相关案例信息占位
        related_cases_infos = [""] * len(batch_agents_list)

        print(f"Batch {step+1} mean field: {mean_field[-1][:120]}")

        # 构建带 mean_field 的提示词
        batch_prompts = [
            build_prompt(state, topic, hot_text, mean_field[-1], related_case, alg=alg,
                         model_type=model_type, evidence_pack=ev)
            for state, hot_text, related_case, ev in zip(
                batch_states, latest_hot_comment_texts, related_cases_infos, evidences
            )
        ]

        # 真实评论（ground truth）
        batch_true_actions = list(batch_agents['text'])
        # 初始化生成评论为真实评论，必要时会被覆盖
        generated_comments = batch_true_actions.copy()

        # 是否执行生成（在 simulation_start 之后才模拟生成）
        if generate_true:
            is_before_simulations = start_idx + batch_size < simulation_start
            if not is_before_simulations:
                print("========= simulation ========")
                if "gpt" in model_type:
                    # OpenAI GPT 系列调用
                    try:
                        for i, prompt in enumerate(batch_prompts):
                            response = client.chat.completions.create(
                                model=a_model,
                                messages=[{"role": "user", "content": prompt}],
                                temperature=0.8,
                                max_tokens=80,
                                top_p=0.85,
                            )
                            generated_comments[i] = response.choices[0].message.content.split('\n')[0]
                    except Exception as e:
                        print(f"调用OpenAI API出错: {e}")
                        generated_comments = ["（OpenAI API 调用失败）"] * len(batch_prompts)
                elif "DeepSeek" in model_type:
                    # 本地 vLLM 异步调用 DeepSeek 接口
                    try:
                        generated_comments = asyncio.run(
                            async_generate_with_vllm(
                                batch_prompts=batch_prompts,
                                model_name=a_model,
                                temperature=0.8,
                                top_p=0.85,
                                max_tokens=200
                            )
                        )
                    except Exception as e:
                        print(f"调用 vLLM 异步接口出错: {e}")
                        generated_comments = ["（OpenAI API 调用失败）"] * len(batch_prompts)
                elif "ds" in model_type:
                    # DeepSeek 云端调用
                    try:
                        for i, prompt in enumerate(batch_prompts):
                            response = client.chat.completions.create(
                                model="deepseek-chat",
                                messages=[
                                    {"role": "system", "content": "You are a helpful assistant"},
                                    {"role": "user", "content": prompt},
                                ],
                                temperature=0.8,
                                max_tokens=80,
                                top_p=0.85,
                                stream=False,
                            )
                            generated_comments[i] = response.choices[0].message.content.split('\n')[0]
                    except Exception as e:
                        print(f"调用OpenAI API出错: {e}")
                        generated_comments = ["（OpenAI API 调用失败）"] * len(batch_prompts)
                else:
                    # 本地 HuggingFace 模型生成
                    generated_comments = generate_batch_comments(batch_prompts, tokenizer, a_model, device)
        else:
            print(f"Batch {step + 1} -- True comment = {batch_true_actions}")

        # 可选：带人工干预/关键词干预的分支
        if alg == "mf_w_inter":
            # 第 5 批（step == 4）指定干预文本
            if step == 4:
                targets = [
                    (1, "真的假的？"),
                    (3, "求真相"),
                    (5, "我不相信，奥运会又不是闹着玩的？"),
                    (7, "等待真相，不要传谣！请大家理智看待！！"),
                ]
                for idx, txt in targets:
                    if idx < len(generated_comments):
                        generated_comments[idx] = txt

        elif alg == "mf_w_key":
            # 第 5 批干预关键词；第 6 批用真实评论覆盖部分生成
            if step == 4 and generated_comments:
                generated_comments[-1] = "真的假的？"
            if step == 5 and "batch_true_actions" in locals() and batch_true_actions:
                for idx in (1, 3):
                    if idx < len(generated_comments) and idx < len(batch_true_actions):
                        generated_comments[idx] = batch_true_actions[idx]

        print(f"Batch {step + 1} ---------------------------------------------")
        print("\n".join(generated_comments))

        print(f"Batch {step + 1} ---------------------------------------------")
        print('\n'.join(generated_comments))

        # 计算 log_prob（仅本地可得逐 token 概率的模型才计算）
        if "gpt" not in model_type and "ds" not in model_type and "DeepSeek" not in model_type:
            try:
                batch_log_probs = calculate_log_probs(
                    model=a_model,
                    tokenizer=tokenizer,
                    prompts=batch_prompts,
                    true_actions=batch_true_actions,
                    max_length=600,
                    device=device
                )
            except Exception as e:
                print(f"计算 log_prob 出错: {e}")
                # 新增：异常兜底，返回张量占位，避免后续崩溃
                batch_log_probs = torch.tensor([0.])
        else:
            # 新增：API/不支持 logprob 的模型返回张量占位
            batch_log_probs = torch.tensor([0.])

        # 记录结果
        for i, agent in enumerate(batch_agents_list):
            results.append({
                'step': step + 1,
                'agent_index': start_idx + i + 1,
                'topic': topic,
                'state': batch_states[i],
                'generated_comment': generated_comments[i],
                'real_comment': agent['text'],
                # 若是张量则取 mean().item()，否则原样
                'log_prob': batch_log_probs.mean().item() if hasattr(batch_log_probs, 'mean') else batch_log_probs,
                'mf_loss': mf_loss.item(),
                'mean_field': mean_field[-1],
                'hot_count': agent['hot_count'],
                'evidence_used': [e['text'] for e in evidences[i]] if evidences[i] else []
            })

        # mean field 更新（仅 alg 包含 "mf" 时）
        if "mf" in alg:
            # 将检索证据扁平化，取每条的前2条证据作为输入
            flat_ev = []
            for ev in evidences:
                flat_ev.extend(ev[:2])
            mean_field_text, mf_loss = calculate_mean_field(
                topic,
                batch_states,
                generated_comments,
                mean_field[-1],
                mf_model,
                device=device,
                alg=alg,
                model_type=model_type,
                client=client,
                use_real_action=False,
                tokenizer=tokenizer,
                use_vllm=False,
                evidence=flat_ev
            )
            mean_field.append(mean_field_text)

        # 将新生成的评论加入动态检索库，供后续检索使用
        new_docs = []
        for ag, com in zip(batch_agents_list, generated_comments):
            new_docs.append({
                "id": f"sim_{step}_{ag['uid']}",
                "text": com,
                "topic": "weibo",
                "timestamp": now_ts(),
                "author": ag['uid'],
                "src_cred": min(1.0, 0.2 + 0.8 * (ag.get('followers_count', 0) / 1e6)),
                "risk": 0.1,
                "hot": ag.get('hot_count', 0),
                "meta": {"step": step}
            })
        rag_store.add_batch(new_docs)

    return pd.DataFrame(results)

import torch  # 确保 generate_batch_comments 里的 torch 可用

def generate_batch_comments(batch_prompts, tokenizer, a_model, device, max_new_tokens=80):
    """
    使用本地 Hugging Face 模型批量生成文本。
    - 采用左填充，保持对齐
    - 截断到模型可接受长度
    - 解码后取首行作为生成结果
    """
    try:
        inputs = tokenizer(
            batch_prompts,
            return_tensors="pt",
            truncation=True,
            padding=True
        ).to(device)
        input_tokens = inputs["input_ids"]
        input_len = inputs['attention_mask'].shape[1]
        with torch.no_grad():
            outputs = a_model.generate(
                input_tokens,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.8,
                top_k=50,
                top_p=0.85,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                repetition_penalty=1.2
            )
        outputs_list = outputs.tolist()
        generated_comments = []
        for i, output in enumerate(outputs_list):
            # 只取新生成部分
            new_tokens = output[input_len:]
            generated_text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip().replace("\u200b", "").split('\n')[0]
            generated_comments.append(generated_text if generated_text else "（空生成）")
        return generated_comments
    except Exception as e:
        print(f"调用本地模型出错: {e}")
        return ["（生成失败）"] * len(batch_prompts)

def evaluate(test_dir, test_file_name, comment_n, alg, model_type, tokenizer, a_model, mf_model, batch_size, generate_true=True, simulation_start=100):
    """
    对单个测试文件进行评估，返回汇总结果 DataFrame。
    """
    selected_files = [os.path.join(test_dir, test_file_name)]
    all_results = pd.DataFrame()
    for file_i, file_path in enumerate(selected_files):
        print("-" * 50)
        print(f"TEST FILE {file_i}")
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        file_results = run_simulation(data, comment_n, tokenizer, a_model, mf_model,
                                      batch_size=batch_size, alg=alg, model_type=model_type,
                                      generate_true=generate_true, simulation_start=simulation_start)
        print(f"average log p = {file_results['log_prob'].mean()}, average mean field loss = {file_results['mf_loss'].mean()}")
        file_results['file'] = file_path
        all_results = pd.concat([all_results, file_results], ignore_index=True)
    return all_results

def runner(alg, model_type, test_name, comment_n, a_MODEL_NAME, mf_MODEL_NAME, generate_true=True, simulation_start=100, batch_size=16):
    """
    入口封装：加载模型/分词器，调用 evaluate。
    """
    a_model_name = MODEL_PATH + a_MODEL_NAME
    mf_model_name = MODEL_PATH + mf_MODEL_NAME
    test_dir = '../data/rumdect/Weibo/test'

    # 按 model_type 配置客户端或本地模型
    if "gpt" in model_type:
        a_model = model_type
        tokenizer = None
        mf_model = model_type
    elif "ds" in model_type:
        a_model = "deepseek-chat"
        tokenizer = None
        mf_model = None
    elif "DeepSeek" in model_type:
        a_model = model_type
        tokenizer = None
        mf_model = model_type
    else:
        if "mf" in alg:
            mf_model = AutoModelForCausalLM.from_pretrained(mf_model_name, torch_dtype=torch.float16).to(device)
            if a_MODEL_NAME != mf_MODEL_NAME:
                a_model = AutoModelForCausalLM.from_pretrained(a_model_name, torch_dtype=torch.float16).to(device)
            else:
                a_model = mf_model
        else:
            a_model = AutoModelForCausalLM.from_pretrained(a_model_name, torch_dtype=torch.float16).to(device)
            mf_model = None
        tokenizer = AutoTokenizer.from_pretrained(a_model_name)
        tokenizer.padding_side = "left"
        tokenizer.pad_token = tokenizer.eos_token

    evaluation_results = evaluate(test_dir, test_name, comment_n, alg, model_type, tokenizer,
                                  a_model, mf_model, batch_size=batch_size,
                                  generate_true=generate_true, simulation_start=simulation_start)
    return evaluation_results

import argparse

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--comment_n", type=int, default=300)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--simulation_start", type=int, default=100)
    parser.add_argument("--alg", type=str, default='mf')
    parser.add_argument("--model", type=str, default='1.5B')
    parser.add_argument("--task", type=str, default='')
    parser.add_argument("--file_name", type=str, default='retirement')
    return parser.parse_args()

def find_file_info(file_name):
    """
    在 data 映射中查找给定 topic 名称对应的文件路径信息。
    """
    for file_class, topics in data.items():
        if file_name in topics:
            return file_class, topics[file_name]
    return None, None

if __name__ == "__main__":
    args = parse_args()
    comment_n = args.comment_n
    generate_true = True
    ALG = args.alg
    simulation_start = args.simulation_start
    MODEL_PATH = ""  # 填你的模型路径
    file_name = args.file_name
    model_type = args.model
    batch_size = args.batch_size

    # 根据算法/模型大小选择默认模型名
    if ALG in ['state', 'hot', 'pre']:
        a_MODEL_NAME = f"Qwen2-{model_type}-Instruct"
        mf_MODEL_NAME = f"Qwen2-{model_type}-Instruct"
    elif ALG in ['mf', 'mf_w_key', 'mf_w_inter']:
        if model_type == "1.5B":
            a_MODEL_NAME = "qwen2-1.5B-policy-0324-prompt"
            mf_MODEL_NAME = "qwen2-1.5B-mf-0319"
        elif model_type == "7B":
            a_MODEL_NAME = f"Qwen2-{model_type}-Instruct"
            mf_MODEL_NAME = f"Qwen2-{model_type}-Instruct"
        elif "gpt" in model_type:
            a_MODEL_NAME = model_type
            mf_MODEL_NAME = model_type
        elif "DeepSeek" in model_type:
            a_MODEL_NAME = model_type
            mf_MODEL_NAME = model_type
    elif ALG == 'mf_wo_sfta':
        a_MODEL_NAME = "Qwen2-1.5B-Instruct"
        mf_MODEL_NAME = "qwen2-1.5B-mf-0319"
    elif ALG == 'mf_wo_sft_mf':
        a_MODEL_NAME = "qwen2-1.5B-policy-0324-prompt"
        mf_MODEL_NAME = "Qwen2-1.5B-Instruct"
    elif ALG == 'mf_wo_sft_mf_a':
        a_MODEL_NAME = "Qwen2-1.5B-Instruct"
        mf_MODEL_NAME = "Qwen2-1.5B-Instruct"
    elif ALG == 'state_sft':
        a_MODEL_NAME = "qwen2-1.5B-state-0220"
        mf_MODEL_NAME = "Qwen2-1.5B-Instruct"
    else:
        print("ERROR ALG NAME!")
        a_MODEL_NAME = None
        mf_MODEL_NAME = None
    args.a_MODEL_NAME = a_MODEL_NAME
    args.mf_MODEL_NAME = mf_MODEL_NAME

    # 话题到文件的映射
    data = {
        "News": {
            "sewage": "3533780360431082.json",
            "weibo": "3472189711824480.json",
            "traffic": "3455278454240838.json",
            "fund": "3437038370353137.json",
            "bank": "13347733575.json",
            "towing": "3910494551004498.json",
            "suicide": "3549913478403360.json",
            "child": "3552389523111081.json",
            "collapse": "3554968256246645.json",
            "death": "3555026469159732.json",
            "pollution": "3555670261721720.json",
            "protest": "3558766337240721.json"
        },
        "Sports": {
            "liuxiang": "3476720403686044.json",
            "hengda": "3911688812086927.json",
            "football": "3917810986061517.json"
        },
        "Politics": {
            "retirement": "3454256721550776.json",
            "property": "3479678805595388.json",
            "wage": "3918809943738630.json",
            "corruption": "3549735002472473.json",
            "incense": "3557586148357412.json"
        },
        "Technology": {
            "phone": "3476379494883694.json",
            "apple": "3556418781490303.json",
            "jac": "3556525094196431.json",
            "vw": "3556597777008259.json",
            "visitors": "3558335318239831.json"
        },
        "Health": {
            "water": "3466379833885944.json",
            "durian": "3607987484215361.json",
            "explosion": "3549696167557624.json",
            "mengniu": "3551764454340038.json",
            "bug": "3557714938525397.json"
        },
        "Crime": {
            "attack": "3909189702979876.json",
            "rape": "3545636475076588.json",
            "murder": "3546008959383242.json",
            "settlement": "3549679364631318.json",
            "hit": "3550671498093079.json",
            "smuggling": "3551712554354222.json",
            "substitute": "3552907573807786.json",
            "prostitution": "3552968810662725.json",
            "defense": "3553871978592378.json",
            "crush": "3557585443383199.json",
            "vice": "3558061107430414.json"
        },
        "Culture": {
            "kangxi": "3464863219571406.json",
            "conspiracy": "3463394076393322.json",
            "lobster": "3466544342618479.json",
            "houge": "3555198087457574.json",
            "china": "3548612241976905.json",
            "lyrics": "3549364918002421.json",
            "meaning": "3552073255524560.json",
            "festival": "3552919997329099.json",
            "joke": "3556530529722533.json",
            "leslie": "3556608481082010.json"
        }
    }

    # 查找文件类别与路径
    file_class, test_files = find_file_info(file_name)
    args.file_class = file_class

    # 执行评估
    evaluation_results = runner(ALG, model_type, test_files, comment_n,
                                a_MODEL_NAME, mf_MODEL_NAME,
                                generate_true=True, simulation_start=simulation_start,
                                batch_size=batch_size)

    # 保存结果
    current_time = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    path = mf_MODEL_NAME if mf_MODEL_NAME == a_MODEL_NAME else mf_MODEL_NAME + "/" + a_MODEL_NAME
    OUTPUT_PATH = f'save_data/{path}/evaluation/'
    os.makedirs(OUTPUT_PATH, exist_ok=True)
    output_file = os.path.join(
        OUTPUT_PATH,
        f'{file_class}_{file_name}_{ALG}_start_{simulation_start}_n_{comment_n}_s_{seed_num}_evaluation_results_{current_time}.csv'
    )
    evaluation_results.to_csv(output_file, index=False)
    print(f"评估结果已保存至 {output_file}")

    # 记录运行参数与输出路径
    args_dict = vars(args)
    args_dict['output_file'] = output_file
    task = args.task
    saved_paths_file = f'save_data/{task}/{model_type}/saved_file_paths.json' if task else 'save_data/saved_file_paths.json'
    os.makedirs(os.path.dirname(saved_paths_file), exist_ok=True)
    if os.path.exists(saved_paths_file):
        with open(saved_paths_file, 'r') as f:
            saved_data = json.load(f)
    else:
        saved_data = []
    saved_data.append(args_dict)
    with open(saved_paths_file, 'w') as f:
        json.dump(saved_data, f, indent=4)
    print(f"文件路径和参数已记录到 {saved_paths_file}")