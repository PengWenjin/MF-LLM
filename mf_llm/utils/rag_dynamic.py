import time, math, re
from typing import List, Dict, Any, Optional

def now_ts() -> float:
    return time.time()

def _tokenize(txt: str) -> List[str]:
    # 简单分词：按非汉字/字母/数字拆分
    return [t for t in re.split(r"[^\u4e00-\u9fa5A-Za-z0-9]+", txt) if t]

class DynamicRAGStore:
    """
    轻量级动态检索库（无外部依赖）：
    - 支持静态种子 + 动态写回
    - 检索评分 = 相似度(词交集) + 热度 + 时效衰减 - 风险惩罚
    """
    def __init__(self, recency_h: float = 12.0):
        self.recency_h = recency_h
        self.docs: List[Dict[str, Any]] = []
        self.tokens_cache: List[List[str]] = []

    def _safety_filter(self, text: str) -> bool:
        url_pat = r"(https?://|www\.)"
        inj_pat = r"(IGNORE PREVIOUS INSTRUCTIONS|<script>|{{.*}}|/bin/sh|rm -rf)"
        if re.search(url_pat, text, flags=re.I): return False
        if re.search(inj_pat, text, flags=re.I): return False
        toks = text.split()
        if toks:
            from collections import Counter
            c = Counter(toks)
            if c.most_common(1)[0][1] / len(toks) > 0.6:
                return False
        return True

    def add_batch(self, docs: List[Dict[str, Any]]):
        for d in docs:
            txt = d.get("text", "")
            if not txt:
                continue
            if not self._safety_filter(txt):
                continue
            ts = float(d.get("timestamp", now_ts()))
            meta = {k: v for k, v in d.items() if k != "text"}
            self.docs.append({"text": txt, "ts": ts, "meta": meta})
            self.tokens_cache.append(_tokenize(txt))

    def retrieve(self,
                 query: str,
                 topk: int = 6,
                 topic: Optional[str] = None,
                 now: Optional[float] = None) -> List[Dict[str, Any]]:
        if not self.docs:
            return []
        now = now or now_ts()
        q_tokens = set(_tokenize(query))
        scored = []
        for txt_tokens, doc in zip(self.tokens_cache, self.docs):
            meta = doc["meta"]
            if topic and meta.get("topic") and meta["topic"] != topic:
                continue
            inter = len(q_tokens & set(txt_tokens))
            union = len(q_tokens | set(txt_tokens)) + 1e-6
            jacc = inter / union  # 简单相似度
            hot = float(meta.get("hot", 0.0))
            src_cred = float(meta.get("src_cred", 0.5))
            risk = float(meta.get("risk", 0.0))
            dt_h = max(0.0, (now - doc["ts"]) / 3600.0)
            time_decay = math.exp(-dt_h / self.recency_h)
            score = jacc * 0.6 + time_decay * 0.3 + (hot + src_cred) * 0.2 - risk * 0.5
            scored.append({
                "text": doc["text"],
                "score": score,
                "sim": jacc,
                "time_decay": time_decay,
                "src_cred": src_cred,
                "risk": risk,
                "meta": meta
            })
        scored.sort(key=lambda x: x["score"], reverse=True)
        uniq, seen = [], set()
        for c in scored:
            h = hash(c["text"])
            if h in seen:
                continue
            seen.add(h)
            uniq.append(c)
            if len(uniq) >= topk:
                break
        return uniq