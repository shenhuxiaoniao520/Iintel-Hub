# 开发日志

## 骨架
- 项目初始化：RSS/Atom 多源抓取 → URL 去重 → SQLite 存储 → CLI（fetch/list/stats）
- 4 个信息源 53 条数据跑通，首个 pytest 用例

## LLM 打分
- 接入 DeepSeek：批量 JSON 调用，兴趣打分 + 中文摘要（53 条 6 次请求）
- `.env` 管理 API key，list --top 按评分查看

## 去重 + 调度
- 标题 bigram 相似度去重（重复条目不消耗 LLM token）
- APScheduler 常驻调度：抓取 → 去重 → 打分自动循环

## RAG 知识库
- 本地 embedding 选型：bge-small-zh 区分度不足（0.357 vs 0.348）→ 实验驱动换 multilingual-e5-large + 官方 query/passage 前缀
- numpy 余弦检索 + 带引用的 LLM 回答

## Web 界面
- FastAPI + 单页面：高分榜 / 最新 / 问答三视图

## 系统补全
- 修缺陷：调度链漏了向量索引 → 收敛 run_full 统一流水线
- 仪表盘、AI 导读、关键词搜索、一键运行、问答历史
- 修故障：LLM 非法 JSON 致 500 → 解析兜底 + 单批重试 + 批次故障隔离（+3 回归测试）
- 信息源 4 → 10（机器之心 RSS 已关停，换 V2EX）

## evals 评估体系
- 30 条检索用例（top-5 命中率）+ 32 条评分人工标注（一致率）
- `python -m intel_hub eval` 一键复跑；摘要 prompt 去八股

## 全文级混合检索 RAG
- 正文抓取（trafilatura，192/200 成功）→ 段落分块（500 字带重叠）→ 1207 块向量索引
- 混合检索：向量 + FTS5(trigram) 关键词 RRF 融合；查询改写（失败降级）
- **eval 抓出 27% 回退**（15/15 → 11/15）：诊断为标题信号稀释 + FTS AND 过苛 → 修复回 14/15
- 记录：docs/troubleshooting.md 新增"问题 6"

## 领域归类 + 翻页
- LLM 打分时顺带标注领域（8 大类零额外成本），存量 200 条全量重标（顺带应用新摘要 prompt）
- 列表页翻页 + 每页 20/50/100 + 领域筛选覆盖列表与导读；导读条数放开到 100
- eval 复跑：检索 14/15，评分一致率 91% → 94%（FP 清零）；测试 28 个

## Docker 化
- Dockerfile（依赖层缓存 + e5 模型烘进镜像 + 国内构建镜像源参数）+ compose 双容器（web/scheduler）+ docs/deployment.md

---

## 当前状态速览
- 数据：200+ 条情报 / 192 篇全文 / 1207 块索引 / 10 源 / 8 领域
- 指标：检索命中率 26/30(30 条用例) · 评分一致率 94% · 单次问答 ≈0.003 元
- 服务：`python -m intel_hub serve` → http://localhost:8000

## 下一步（按优先级）
1. **云服务器部署**：按 docs/deployment.md 实测构建，拿到外网 demo 链接
2. 评估集持续扩容：检索用例已从 15 条扩至 30 条（命中率 26/30，未命中均为跨语言边界），随语料继续补充；评分标注 32 条同样待扩
3. 可选：rerank 模型精排（cross-encoder，对付语义拥挤场景）；领域 badge 点击直达筛选
