# intel-hub · 个人情报聚合系统

多源信息采集 → 智能去重与 LLM 筛选摘要 → 每日简报 → 可追问的 RAG 知识库。

## 当前进度

- [x] RSS/Atom 多源抓取，单源失败不拖垮整轮
- [x] 按 URL 去重，SQLite 存储
- [x] LLM 筛选打分与中文摘要（DeepSeek，批量 JSON 输出）
- [x] 标题相似度去重（同一新闻多源重复自动标记，不浪费 LLM token）
- [x] 定时调度：抓取 → 去重 → 打分 → 正文 → 分块 → 索引 全自动循环（APScheduler）
- [x] RAG 知识库问答（全文级）：正文抓取（trafilatura）→ 段落分块（500 字带重叠，每块拼标题防信号稀释）→ e5-large 向量索引（1207 块）；混合检索 = 向量语义 + FTS5(trigram) 关键词 RRF 融合；查询改写（失败自动降级）；带引用的 LLM 回答
- [x] Web 界面（FastAPI + 单页面）：今日 AI 导读 / 高分榜 / 最新 / 关键词搜索 / 知识库问答（含历史）/ 一键运行完整流水线 / 数据仪表盘
- [x] evals 评估体系：30 条检索用例 top-5 命中率 **26/30（87%）**（混合检索版，曾抓出 27% 回退并修复；未命中均为跨语言边界 case），评分一致率 **94%**（32 条人工标注，2 条不一致均为预标记边界 case）；`python -m intel_hub eval` 一键复跑
- [x] 领域归类（LLM 打分时顺带标注 8 大领域，零额外成本）+ 列表/导读按领域筛选 + 翻页
- [x] Docker 化：Dockerfile（embedding 模型烘进镜像，构建可配国内镜像源）+ compose（web + scheduler 双容器）+ [部署文档](docs/deployment.md)（本机无 Docker 环境，构建在服务器侧验证）

## 快速开始

```bash
python -m venv .venv
source .venv/Scripts/activate   # Windows Git Bash
pip install -r requirements.txt

python -m intel_hub fetch      # 抓取所有信息源（自动去重）
python -m intel_hub enrich     # LLM 打分 + 生成摘要
python -m intel_hub embed      # 建立向量索引（BGE-M3，本地运行）
python -m intel_hub ask "问题" # 向知识库提问（带引用来源）
python -m intel_hub list --top # 按评分查看
python -m intel_hub run        # 常驻模式：按 config.yaml 间隔自动循环
```

信息源与兴趣画像在 `config.yaml` 中配置，API key 放 `.env`（不提交 git）。

## 测试

```bash
pytest
```

## 文档

- [问题记录与设计决策](docs/troubleshooting.md)：开发中全部故障的复盘（现象→根因→解决→教训）与关键设计决策
