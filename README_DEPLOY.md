# 云端核心版：不用 Git 的网页上传部署

这个文件夹是**精简后的公开链接包**：

- 保留：任务准入评估、公开数据核验、历史中心、说明页；
- 不包含 Nexent / MCP / smolagents 依赖，因此「Nexent 决策智能体」页签会提示
  “当前部署未安装智能体依赖”，不会伪造成功；
- 数据已带 `data/official/`，打开即可看 GB 回放、Eagle 回测、青海因子与进化图；
- 智能体完整演示请用本地环境或华为云 ECS 跑主项目。

## 一、创建 GitHub 仓库

1. 浏览器登录 https://github.com
2. 右上角 **+ → New repository**
3. Repository name 填 `green-compute-admission`
4. 选 **Public**（Private 也可以，Streamlit Cloud 授权后能读）
5. **不要**勾选 “Add a README file”
6. Create repository

## 二、网页上传（不需要安装 Git）

1. 在新建的仓库页点 **Add file → Upload files**
2. 打开本文件夹 `deploy_cloud`，按 `Ctrl+A` 选中**里面的所有内容**
   （`app.py`、`business.py`、`providers`、`data`、`docs`、`requirements.txt`…）
3. 把它们拖进 GitHub 的上传框
   - **不要**把 `deploy_cloud` 文件夹本身拖进去，否则仓库里会多一层目录，`app.py` 路径就错了
   - 上传后确认仓库根目录直接能看到 `app.py`
4. 下方 Commit changes，提交到 `main`

> GitHub 网页一次最多 100 个文件；本包约 25 个文件，没问题。
> 如果拖拽不稳定，改用 GitHub Desktop（图形界面，不用命令行）上传同一个文件夹。

## 三、部署到 Streamlit Community Cloud

1. 打开 https://share.streamlit.io → 用 GitHub 登录
2. **New app** → **Deploy a public app from GitHub**
3. Repository 选 `green-compute-admission`，Branch 选 `main`，Main file path 填 `app.py`
4. **Advanced settings**：
   - Python version：**3.12**
   - Secrets：
     ```toml
     LLM_API_BASE = "https://api.siliconflow.cn/v1"
     LLM_API_KEY = "你的 key"
     LLM_MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
     ```
     （核心版不调用 LLM，但填上不影响；以后换完整版可直接用）
5. **Deploy**，等构建完成，得到：
   ```
   https://<app名>.streamlit.app
   ```

## 四、验收

- 无痕窗口打开链接，确认不是 `localhost`；
- 切五个页签：智能体页签应显示“当前部署未安装智能体依赖”，其余四个正常；
- 用例 1 能出建议接入与碳排指标；
- 公开数据页显示“SHA-256 一致”；
- 评审前 10 分钟先打开一次，避免免费实例休眠。

## 五、如果要让公开链接也带智能体

需要完整依赖（Nexent/MCP/smolagents）。两条路：

1. **华为云 ECS**：按主项目 `DEPLOY.md` 方案 C 安装 `requirements.txt`；
2. **本地上传完整版**：把主项目（而不是本文件夹）推到 GitHub，用 `main` 分支部署；
   若构建在 `nexent` 处失败，说明该包在云端不可安装，改用 ECS。

## 六、安全提醒

- 不要把 `.env` 或任何 API Key 提交到 GitHub；
- 这个包不含 `.env`，只通过 Streamlit Secrets 注入；
- 公开链接没有登录鉴权，拿到的人都能用；比赛结束后轮换 Key。
