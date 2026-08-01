# 部署文档

## 服务器要求

- 配置：**≥ 2C4G**（e5-large 本地推理吃内存，2G 会 OOM）；磁盘 ≥ 10G
- 系统：任意带 Docker 的 Linux（Ubuntu 22.04 为例）
- 成本参考：阿里云/腾讯云轻量应用服务器约 ¥50-100/年（学生机更便宜）

## 部署步骤

```bash
# 1. 装 Docker（Ubuntu）
curl -fsSL https://get.docker.com | bash

# 2. 拉代码
git clone <你的仓库地址> intel-hub && cd intel-hub

# 3. 配置（两处）
cp config.yaml config.yaml.bak   # 按需改信息源/兴趣画像
cat > .env <<'EOF'
DEEPSEEK_API_KEY=sk-你的key
EOF

# 4. 构建并启动（国内构建加镜像源参数）
docker compose build --build-arg HF_ENDPOINT=https://hf-mirror.com
docker compose up -d

# 5. 验证
curl http://localhost:8000/api/stats
```

启动后两个容器：`web`（8000 端口）和 `scheduler`（定时抓取，间隔见 config.yaml）。

## 外网访问

- 安全组/防火墙放行 8000 端口即可 `http://服务器IP:8000`
- 有域名的话前面套一层 Nginx 反代 + HTTPS（Caddy 更省事：`intel.example.com { reverse_proxy :8000 }`）

## 运维

```bash
docker compose logs -f web        # 看日志
docker compose restart            # 重启
docker compose down && docker compose up -d --build   # 更新代码后重建
```

数据都在 `./data/intel_hub.db`（SQLite 单文件），备份 = 复制这个文件。

## 说明

- 本 Dockerfile 在开发机（无 Docker 环境）未做构建实测，首次在服务器构建如遇问题优先看模型下载环节（配 `HF_ENDPOINT` 构建参数）。
- embedding 模型已烘进镜像（约 3GB 镜像），首次构建慢、之后启动秒级。
