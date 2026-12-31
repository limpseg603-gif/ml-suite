# 机器学习三系统 · ML Suite

> 一个本机入口、一套视觉，把三个独立的机器学习系统收敛为一个可交互的 Web 应用：房价回归、水质分类、信封邮政编码检测。

![系统总览](web/public/favicon.svg)

## 三套系统

| 系统 | 任务 | 关键结果 |
|---|---|---|
| 房价回归（`#/house`） | 宁波二手房总价预测，2,814 条 × 136 维特征 | HistGradientBoosting：R² **0.750** / RMSE **137.1 万** / MAPE **17.6%**；泄漏消融（仅面积 0.588 → 含单价 1.000 → 本方案 0.750）量化特征泄漏 |
| 水质分类（`#/water`） | 全国地表水水质分类，19,583 条监测数据 | 随机森林 **99.32%** / macro-F1 **0.9839**，超过自实现 GB 3838 规则基线（95.13% / 0.8833）；内嵌实时爬虫 |
| 邮编检测（`#/postal`） | 手写信封 6 位邮编定位与识别 | CSP + FPN 轻量 PAN + 解耦双尺度头（590,894 参数）：mAP@0.5 **0.9954**，干净测试集整串准确率 **100%**；320 / 640 双模型 × 四方向 TTA 支持真实拍照 |

![房价指标](01_房价回归/figures/fig_1_6_metrics.png)
![邮编识别](03_邮编检测/figures/fig_3_4_map.png)

## 交互能力

- 房价：14 项输入 → 四模型总价对比、±1 RMSE 区间、特征重要性与相似房源。
- 水质：省份 / 流域切换即时重判，9 项指标 → 四模型 + GB 3838 单因子规则双标记与阈值刻度，可抓取最新全国快照。
- 邮编：上传 / 摄像头拍照 → 6 位结果、逐位置信度、标注图、SQLite 历史检索。
- 前端**零外网请求**：React 生产包由 FastAPI 托管，字体走系统栈，动效为随包打包的 GSAP。

## 快速开始

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# 前端（仅首次 / 改动前端后）
cd web && npm install && npm run build && cd ..

# 启动统一服务
python server.py        # http://127.0.0.1:8520
```

> **关于模型权重**：仓库为源码与结果（指标 JSON / 图表），未包含训练好的模型文件（约 50 MB）与合成信封数据集（约 500 MB）。按下面命令可完整复现；各 `results/` 内的指标与图表即由这些脚本产出。

```bash
# 01 房价
cd 01_房价回归 && python src/prepare.py && python src/train.py && python src/analyze.py && cd ..
# 02 水质
cd 02_水质分类 && python src/prepare.py && python src/train.py && cd ..
# 03 邮编（先合成数据，再训练）
cd 03_邮编检测 && python src/gen_dataset.py && python src/train.py && python src/analyze.py && cd ..
```

## 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/house/meta`、`/api/house/predict` | 选项 / 指标；14 项输入 → 四模型总价与区间 |
| GET | `/api/water/meta`、`/api/water/predict` | 省份 / 流域 / 指标定义；9 指标 → 模型 + 规则 |
| POST | `/api/water/crawl` | 抓取最新全国水质快照 |
| GET | `/api/postal/meta`、`/api/postal/history` | 检测器指标；历史检索 |
| POST | `/api/postal/detect` | multipart 上传 → 邮编、逐位置信度、标注图、入库 |

## 目录

```
server.py                 FastAPI：三组接口 + 静态图 + SPA 托管
web/                      React 18 + Vite（LumiClay 设计令牌）
01_房价回归/              数据、源码、指标 JSON、图表
02_水质分类/              数据、源码、指标 JSON、图表
03_邮编检测/              源码（数据合成 / 模型 / 训练 / 解码 / 分析）、指标 JSON、图表
```

## License

[MIT](LICENSE) © 2026 沈屹涵
