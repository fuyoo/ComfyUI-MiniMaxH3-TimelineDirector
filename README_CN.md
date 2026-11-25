# ComfyUI MiniMax H3 时间线导演台

简体中文 · [English](README.md)

首选入口是 [**MiniMaxH3 全功能合一完全体导演台工作流**](example_workflows/MiniMaxH3全功能合一完全体导演台工作流.json)：
一套轻量工作流同时覆盖文生视频、参考图生视频、参考音频驱动、视频编辑、人物替换、动作迁移、数字人以及手动分段长视频生成，无需为不同任务更换节点图。

## 核心能力：轻量级无限时长视频生成

插件可以把任意目标时长拆成多个连续片段，在一次 ComfyUI 执行中自动完成逐段生成、
所有分段使用同一个种子、上一段 AV Latent 尾部续接、自适应 Drift-Control 视频遮罩、Soft AV 音频连续性、重叠帧去除以及最终音画合并。
只需增加分段数量即可继续延长视频，不依赖已被关闭的通用 Loop PR，也不需要在画布上
手工复制多套采样节点。实际可生成长度只受本机显存、内存、磁盘空间及 ComfyUI 单次执行能力限制。

长视频数字人可将独立音频设为**原音锁定**。插件会按时间线切分原始波形，并通过原生 AV Latent
的 mask/sigma 路径逐段注入，让人物口型继续受音频驱动，同时最终成片完整保留上传的原始音频，不重新生成或改写声音。

[下载全功能合一工作流](example_workflows/MiniMaxH3全功能合一完全体导演台工作流.json) ·
[使用说明](docs/FINITE_SEGMENT_EXPANSION_CN.md) ·
[分段提示词 Agent 规范](docs/MiniMax_H3_循环分段提示词_Agent规范.md) ·
[分段暂存与内存/崩溃救援](docs/SEGMENT_STORE_MEMORY_CN.md)

[![轻量级无限时长工作流](https://github.com/Songssx/ComfyUI-MiniMaxH3-TimelineDirector/releases/download/v0.6.0/infinite-workflow.webp)](example_workflows/MiniMaxH3全功能合一完全体导演台工作流.json)

同一套工作流可以完成文生视频、参考图生视频、参考音频生视频、图片加音频、参考视频编辑、
人物替换、动作迁移、数字人对口型以及无明显劣化、无可见接缝的多段长视频生成。

### 约一分钟直接生成案例

下面两段均为插件一次执行直接生成的 `52.625 秒 / 1263 帧 / 24fps` 成片。点击缩略图播放或下载原始 MP4；
视频和缩略图存放在 GitHub Release，不会增加插件克隆与安装体积。

| 案例一：有限分段 Latent 续写 | 案例二：参考素材 + 48 帧重叠续写 |
| --- | --- |
| [![播放案例一](https://github.com/Songssx/ComfyUI-MiniMaxH3-TimelineDirector/releases/download/v0.6.0/case-finite-segments-60s.webp)](https://github.com/Songssx/ComfyUI-MiniMaxH3-TimelineDirector/releases/download/v0.6.0/H3_finite_segments_60s.mp4) | [![播放案例二](https://github.com/Songssx/ComfyUI-MiniMaxH3-TimelineDirector/releases/download/v0.6.0/case-reference-overlap-60s.webp)](https://github.com/Songssx/ComfyUI-MiniMaxH3-TimelineDirector/releases/download/v0.6.0/H3_reference_overlap48_60s.mp4) |

<p align="center">
  <img src="docs/images/creator-wecom.webp" alt="创作者企业微信联系卡片" width="360">
</p>

<p align="center">
  作者：<strong>石兄松 / Shi Xiongsong</strong><br>
  <a href="https://space.bilibili.com/219572544?spm_id_from=333.40164.0.0">哔哩哔哩</a>
  ·
  <a href="https://www.youtube.com/@shixiongsong">YouTube</a>
</p>

## 功能更新时间线

- **2026-08**：发布素材时间线、参考素材编排、分段提示词与有限分段长视频基础能力。
- **2026-09**：加入全功能合一工作流、原音锁定数字人、SelfLift 二采、低清/高清双层续接、本地预设和 ComfyUI 原生 Loop 节点组。
- **2026-09-15**：合并社区 [PR #9](https://github.com/Songssx/ComfyUI-MiniMaxH3-TimelineDirector/pull/9)，修复 Nodes 2.0 下时间线 DOM 控件宽度同步；感谢 `permissionnine9` 的贡献。
- **2026-10-08**：合并社区 [PR #17](https://github.com/Songssx/ComfyUI-MiniMaxH3-TimelineDirector/pull/17)（`spill-seg-offload`），加入逐段帧卸载及可选 FP16 合并缓存；感谢 `FangZhangTNS` 的贡献。
- **2026-10-14**：新增“MiniMax H3 有限分段采样(低内存版本)”与配套示例工作流，逐段解码、编码和清理后再合并视频；同时修复图片/音频删除按钮被拖拽层遮挡的问题。

一个为 ComfyUI 原生 **MiniMax H3 Reference to Video** 工作流设计的可视化参考素材时间线。它将参考视频、视频原声、固定 Guide、独立图片和独立音频集中到一个类似剪辑软件的界面中。

> 视频生成 Agent 请阅读：[长视频分段生成 Agent 操作规范](docs/AGENT_LONG_VIDEO_GUIDE_CN.md)

## 主要功能

- 多视频时间线：移动、裁剪、分段、删除、吸附和精确数值定位。
- 每个上传视频可独立设置参考宽高；参考尺寸自动对齐到 32，可在不改变最终生成分辨率的情况下减少参考 Latent 计算量。新上传视频默认使用“可编辑参考”。
- 青色生成选区：只有与选区重叠的素材区间参与本次视频参考或 Guide。
- 三种视频用途：`固定Guide`、`可编辑参考`、`仅固定边界`。
- 纯文生视频：不上传任何素材且不启用分段时，素材规划台的全局提示词与当前 GEN 时长会由有限分段采样内部创建标准 H3 空 AV latent；启用手动时间框后也可生成文生长视频。
- 原声同步：视频移动和裁剪时原声保持绑定；“视频原声”开启都会自动进入原声锁定的原生 AV 路径，并在最终输出中使用连续原波形；关闭后固定为静音，不生成替代声音。显式上传的锁定音频优先级更高。
- 低清预览：最高 `480×270 / 12fps` 无声代理，红色播放头可拖动预览。
- 独立素材箱：图片和音频支持多选、外部拖入、删除及拖拽排序；全局图片库与音频库不限制上传总数，
  每个实际生成分段仍遵循 MiniMax H3 的上限，最多使用 9 张参考图和 3 段参考音频。
- 原音锁定：支持长视频数字人和人物唱歌，按分段锁定 AV Latent，并在最终合并时保持源音频内容不变。
- 稳定编号：界面中的 `<Picture 1>`、`<Video 1>`、`<Audio 1>` 与 H3 输入顺序一致。
- 全局与分段提示词：全局提示词可复用于全部片段；任意分段提示词启用后，全局提示词自动失效且要求补全每一段。
- 显存保护：素材在解码时按节点 `width × height` 调整分辨率。
- 长视频数字人：锁定原声走原生 AV mask/sigma 路径，在分段模式下保持音频内容及口型引导。
- 音频输出：可分别输出时间线视频原声合并结果和独立参考音频合并结果。
- 状态保存：时间线编辑状态会写入 ComfyUI 工作流 JSON。

## 长视频主工作流节点

| 节点 | 用途 |
| --- | --- |
| **MiniMax H3 素材规划台** | 编辑素材并输出紧凑的 `素材规划` 与 `Omni素材包`。 |
| **MiniMax H3 Omni 素材包提示词桥** | 将规划台素材送入已安装的 Prompt Rewriter Omni，并只输出 `rewritten_prompt`。 |
| **MiniMax H3 有限分段采样** | 展开普通无环执行图，完成直接 Latent 续写、时间遮罩、采样、去重和合并。**输出模式**默认 `video`（逐段编码成 mp4 再拼成 `Final Video`，内存与时长无关）；改 `frames` 则合并为一整批 `IMAGE`。 |
| **MiniMax H3 有限分段采样(低内存版本)** | 独立节点版本：每段单独解码并编码到 `user/minimax_h3_segment_videos`，最终合并为 `VIDEO`；不保存 Latent，也不提供片段重跑。功能已并入上面的有限分段采样，保留用于旧工作流。 |
| **MiniMax H3 原生循环分段节点组** | 把分段选择、续接准备、采样和结果合并拆开，可在 ComfyUI `Start Loop / End Loop` 中自由组合自定义处理与采样节点。 |
| **MiniMax H3 导出预设** | 连接“素材规划”或“分段规划”，保存纯配置预设，或保存包含引用视频、图片和音频的完整预设文件夹。 |
| **MiniMax H3 本地预设加载器** | 检索本地预设并连接到素材规划台新增的“导入预设”输入。 |
| **MiniMax H3 时间线导演台（兼容）** | 保留原先的一体化工作流和旧工作流兼容性。 |

长视频生成只需连接 **素材规划台「分段规划」→ 有限分段采样「有限分段规划」**。
`MiniMax H3 规划编码器`现在作为公开节点显示，可用于原生 Loop 循环体；旧的一键采样器仍会在内部复用它。

**输出模式怎么选**：`video`（默认）每段解码后立即编码为 MP4 并释放帧内存，最后在编码层拼成
`Final Video`，因此峰值内存与总时长无关、合并阶段不会 OOM，直接把 `Final Video` 接 `SaveVideo` 即可；
需要把整片当 `IMAGE` 做后处理或二采时才改成 `frames`（此时 `Final Video` 为 `None`）。
分段暂存放在 `ComfyUI/user/minimax_h3_segment_videos/<运行编号>/`，不会被重启清理，完成后自动删除；
异常中断可用 `python tools/rescue_segments.py <目录>` 直接拼成 mp4。也可直接打开
[全功能合一低内存视频输出工作流](example_workflows/MiniMaxH3全功能合一低内存视频输出工作流.json)。

### 本地预设

“导出预设”提供两种保存模式：`configuration` 只保存时间线与创作配置；`complete` 还会把引用的
视频、图片和音频复制到同一预设文件夹。结果保存在 `ComfyUI/output/MiniMaxH3_Presets/预设名/`，
不打包 ZIP。把整个文件夹复制到另一套安装的同名目录后，刷新“本地预设加载器”即可使用；
将其输出连接到素材规划台的“导入预设”后运行一次，完整素材、分段、时长和逐段分配会自动写回
规划台并显示在界面中。随后可以断开预设加载器，规划台会保留已经导入的状态并允许继续修改；
也可以在运行前点击规划台顶部“导入预设”立即预览和编辑。

预设只记录可移植的素材编排、提示词、分段和音频锁定等创作信息，不记录工作流、
模型/LoRA 选择、插件版本或 ComfyUI 版本。完整预设在载入时会把素材安全复制到固定的
`ComfyUI/input/minimax_h3_timeline_director/presets/` 子目录；原预设文件夹保持不变。

### 使用 ComfyUI 原生 Loop

新版 ComfyUI 可使用下面的拆分路径。`初始化分段循环`输出的分段数量连接 `Start Loop`
的 `num_iterations`，初始状态连接 `initial_iteration_value`；`合并循环分段`输出的下一循环状态
同时连接 `End Loop` 的 `next_iteration_value` 和 `output_value`，最后由 `完成分段循环`取出结果。

```text
分段规划 ──> 初始化分段循环 ──初始状态──> Start Loop
                  └─分段数量───────────> num_iterations

Start Loop.iteration_index ──> 选择循环分段 ──> 规划编码器
Start Loop.current_iteration_value ───────────────┐
规划编码器 + 模型 + Sigmas ──> 准备循环分段 ──> 用户自选采样 ──> VAE 解码
                                                  └─> 合并循环分段 ──下一状态─> End Loop

End Loop.outputs ──> 完成分段循环 ──> 完整画面 / 音频 / 末段 Latent
```

循环体中的采样可以使用普通 `SamplerCustomAdvanced`，
还可以插入预览、保存和用户自己的处理节点。原来的 **有限分段采样** 继续保留，旧工作流无需修改。

拆分节点可以避免“素材输出连接到前置提示词重写器，再返回同一编码节点”产生的循环：

```text
素材规划台 ──Omni素材包──> Omni提示词桥 ──rewritten_prompt──> 规划编码器
     └────────────────素材规划──────────────────────────────> 规划编码器
```

## 安装

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/Songssx/ComfyUI-MiniMaxH3-TimelineDirector.git
```

重启 ComfyUI 后，搜索 `MiniMax H3` 即可找到节点。

插件以英文作为基础 UI，并通过 ComfyUI 官方本地化机制提供简体中文。它会跟随 ComfyUI
设置中选择的界面语言；切换语言后请刷新前端或重启 ComfyUI。

### 环境要求

- 较新的 ComfyUI，包含原生 MiniMax H3 节点；使用固定 Guide 时还需 `MiniMaxH3AddGuide`。
- MiniMax H3 Ref2VA 对应模型、CLIP、视频 VAE 和音频 VAE。
- Python 3.10 或更高版本。
- 低清代理依赖 ComfyUI 环境中的 `imageio-ffmpeg`。

插件不额外声明 pip 依赖，使用兼容 ComfyUI 通常已经包含的 PyAV、Pillow、NumPy、PyTorch、torchaudio、aiohttp 和 imageio-ffmpeg。

## 示例工作流

插件内置下面四个示例工作流：日常全功能入口、低内存长视频输出、Omni 自动扩写提示词，以及使用 ComfyUI 原生 Loop 自由搭建有限分段生成。

### 1. 全功能合一完全体导演台（推荐）

[下载工作流](example_workflows/MiniMaxH3全功能合一完全体导演台工作流.json)

这是一套 **全任务、轻量级、无需换图** 的主工作流，仅通过素材规划台的素材、时间框和提示词配置，即可完成：

- 无素材单段文生视频。
- 无素材多段文生长视频。
- 图片参考单段生成。
- 图片参考多段生成。
- 图片 + 音频单段参考生成。
- 图片 + 音频多段参考生成及数字人对口型。
- 视频单段可编辑参考、人物替换和动作迁移。
- 长视频手动分段参考生成、人物替换、动作迁移及最终音画合并。

素材规划台的 **分段规划** 直接连接 **MiniMax H3 有限分段采样**。未上传素材时会建立空 AV Latent；上传素材后则按每段分配关系编码参考。用户可以拖动 GEN 时间框定义各段长度与接缝重叠，使用全局提示词复用同一要求，也可以为每段填写独立提示词。插件负责合法帧数对齐、Drift-Control、Soft AV、重叠去除、尾部裁剪和最终合并。

> 插件不会按参考媒体时长自动分段，也不会替用户判断角色是否应当续接。分段范围、相邻段重叠和每段素材均由时间线配置决定；人物替换通常应把原视频设为 `可编辑参考`。

### 2. 全功能合一低内存视频输出

[下载工作流](example_workflows/MiniMaxH3全功能合一低内存视频输出工作流.json)

保留全功能规划台与接缝逻辑，但改用 **MiniMax H3 有限分段采样(低内存版本)**。每段完成后立即解码、编码为临时视频并释放帧内存，最终直接输出 `VIDEO` 给 `SaveVideo`，适合长时长或高分辨率生成。

### 3. 时间规划 + Prompt 提示词生成

[下载工作流](example_workflows/MiniMax_H3时间规划+Prompt提示词生成.json)

在素材规划台基础上加入 **MiniMax H3 Omni 素材包提示词桥**，让 Prompt Rewriter Omni 同时读取有序图片、视频和音频，为当前任务扩写 H3 提示词。适合先由多模态模型理解素材，再进入 H3 生成的工作方式。

> 使用该工作流前必须安装 [MiniMax-H3-Prompt-Rewriter-ComfyUI](https://github.com/pytraveler/MiniMax-H3-Prompt-Rewriter-ComfyUI)。模型、量化方式及显存要求请参考该项目说明。

### 4. 原生 Loop 有限分段示例

[下载工作流](example_workflows/MiniMaxH3原生Loop有限分段示例工作流.json)

使用拆分后的分段节点和 ComfyUI 原生 `Start Loop / End Loop` 组合有限分段生成，便于在循环体中插入自定义处理。该文件是插件随附的只读示例，保留用户配置的原始内容。

## 基本使用方法

1. 设置 `width`、`height` 和 `generation_seconds`。
2. 用 `+ 视频`、`+ 图片`、`+ 音频` 添加素材；也可以把文件直接拖入控件。
3. 移动、裁剪或分段视频，并把青色选区放到本次需要生成的区间。
4. 为每段视频选择用途：
   - `固定Guide`：重叠部分按生成时间位置固定，适合续写和保持运动。
   - `可编辑参考`：只作为 `<Video N>` 参考，不硬锁原人物，适合人物或风格替换。
   - `仅固定边界`：仅固定重叠区首尾帧。
5. 按需设置“视频原声”：开启即锁定原音，关闭即静音输出。
6. 检查底部提示词编号，再连接对应编码或提示词工作流运行。

视频编号按照青色选区内重叠片段在时间线上的从左到右顺序生成。独立图片和独立音频按素材箱显示顺序生成编号，拖拽排序后会同步更新底层输入顺序。

## 长视频分段

推荐分段生成并保留短重叠区：下一段使用上一段末尾镜头作为开头 Guide，提示词中的 `Shot 1` 必须先描述这段重叠参考，再描述新内容。合并时删除后一段重复的固定 Guide 区域。完整规则见 [Agent 操作规范](docs/AGENT_LONG_VIDEO_GUIDE_CN.md)。

### 有限分段直接 Latent 续写

有限分段采样会把上一段 sampled AV Latent 的尾部直接放到下一段开头，避开
`RGB Decode → VAE Encode` 往返。有限分段采样固定使用 Drift-Control，不再提供续接模式
选项。用户填写的重叠帧会向下对齐到 H3 合法时间网格，例如24变成22、48变成39；Latent
续接、解码后裁剪和最终合并始终使用同一个实际重叠值。视频遮罩会同时适配实际重叠对应的
Latent 时间步数量和外部采样器的真实 sigma 调度，可用于加速模型常用的4步、8步以及常规20步：仅对临时视频前缀按采样步动态匹配噪声，保持接缝侧 latent 干净；开启音频
续接时，重叠音频前部保持完全保护，最后8个音频 latent tick 使用半余弦 Soft AV 遮罩逐渐
释放到新生成声音。合并时由后一段的 Soft AV 重叠音频替换前一段末尾，因此渐变会保留在
最终音轨中。所有分段始终使用采样节点设置的同一个种子。旧的
`循环分段提示词`、`Latent 循环续段`、`循环片段去重`以及对 PR #15923 的依赖已经移除。

### 潜空间二采：低清采样 → 潜空间放大 → 高清精修

素材规划台里勾选 **开启二采**，选择 `ComfyUI/models/latent_upscale_models/` 中的 MiniMax H3
2D 放大模型，再设置 **精修步数** 与 **锐度档位**。每个分段会执行三步：

1. 用完整 sigma 调度在 **50% 分辨率** 上采样，得到干净的低清 AV Latent；
2. 用学习型 2D 放大模型在 **潜空间** 把视频流放大回目标尺寸，音频流与时序长度不变；
3. 用 `BasicScheduler` 生成一段短调度，在 **高分辨率** 上再采样（默认 8 步调度取 4 步精修，
   即约 50% 去噪强度）。

这与 SelfLift 的渐进分辨率方案无关：不做噪声加权、不保留低清 carry，放大与精修都在标准
ComfyUI 节点里完成。段与段之间仍然使用 Drift-Control：低清段用低清网格续接上一段，精修段用
高清网格续接上一段，因此接缝逻辑与单采一致。

推荐权重 `minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors`（约 364 MB，Apache-2.0），
来自 [LBH-123-AI/Minimax_h3_latent_Upscaler](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler)。
本插件只支持 2D 版本：3D 版本与 LTX 放大模型会被拒绝并给出提示。锐度档位 1 最贴近原图，
6 最锐；不带档位通道的旧权重会忽略该参数。二采只省采样时间，不减显存——精修仍在目标分辨率
上运行，峰值显存接近直接生成高分辨率。低内存分段采样路径暂不支持二采。

Drift-Control AV 基于 GPL-3.0 项目
[ComfyUI-MiniMaxH3-Contex-Loop](https://github.com/ethanfel/ComfyUI-MiniMaxH3-Contex-Loop)
的实验实现进行适配，目前仅建议用于同镜头长链对照测试。

## 致谢与参考

- 0.8.0 及更早版本曾内置基于 [facok/comfyui-SelfLift](https://github.com/facok/comfyui-SelfLift) 的渐进分辨率二采运行模块；本构建已移除该模块、`MiniMaxH3TimelineSelfLiftSampler` 节点及规划台上的二采控件，只保留单次采样路径。
- 本项目的 Omni 提示词桥及提示词工作流参考并适配了 [pytraveler/MiniMax-H3-Prompt-Rewriter-ComfyUI](https://github.com/pytraveler/MiniMax-H3-Prompt-Rewriter-ComfyUI)。
- MiniMax H3 提示词结构与模型使用方式请参考 [MiniMax-AI/MiniMax-H3](https://github.com/MiniMax-AI/MiniMax-H3)。
- 感谢 ComfyUI 原生 MiniMax H3 与 Guide 节点的维护者。

## 许可

[GPL-3.0](LICENSE)
