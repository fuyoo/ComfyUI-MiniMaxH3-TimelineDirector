# 分段暂存与成片合并（内存说明 / 崩溃救援）

适用节点：`MiniMax H3 Finite Segment Sampler`（时间线分段、逐段采样）。

节点上的 **Output Mode（输出模式）** 决定每段落盘成什么，默认 `video`：

| 输出模式 | 每段落盘形式 | 成片出口 | 峰值内存 |
|---|---|---|---|
| `video`（默认） | 已编码的 mp4 | `Final Video` → `SaveVideo` | 与总时长无关 |
| `frames` | float16 帧批次 `.pt` | `Merged Frames`（整批 IMAGE） | 成片 1 份 + 单段 1 份 |
| `auto` | 由内存估算决定，先按 `frames` 预算 | 二者之一 | 同上 |

> `frames` 模式下 `Final Video` 输出为 `None`，反之 `video` 模式下 `Merged Frames` 只带最后一帧。
> 换模式后要重新把 `SaveVideo` / 下游节点接到对应的输出口。

## 一、每一段存在哪里

每段解码完成后立刻落盘，不进 ComfyUI 的执行缓存。

**`video` 模式**（默认）：已编码 mp4，拼接时只是流拷贝。

```
ComfyUI/user/minimax_h3_segment_videos/<run_key>/segment_001.mp4
                                                  segment_002.mp4
```

**`frames` 模式**：float16 帧批次，合并时需要整片预分配。

```
ComfyUI/user/minimax_h3_finite_segments/<run_key>/segment_0000.pt
                                                  segment_0001.pt
                                                  ...
```

- `<run_key>` 是每次排队的随机 uuid，目录名就是 key
- 文件名编号即播放顺序
- `frames` 模式的内容是 `[帧, 高, 宽, 3]` 的 **float16** 张量（`H3_SEGMENT_STORE_FP32=1` 可改 float32）
- 完成后程序自动删除整个目录
- 崩溃残留的目录会在下次新任务启动时按时间清理（`frames` 12 小时、`video` 24 小时）；`_MAX_RUNS` 只约束活着的 run

体积估算：720p × 3 通道 × float16 ≈ **每帧 5.6 MB**。477 秒（11446 帧）约 61 GB。
`video` 模式的 mp4 落盘体积约为它的 1/50。

> **为什么不放在 `temp/`**：ComfyUI 每次启动都会整个 `shutil.rmtree` 掉 temp 目录
> （`app.assets.lifecycle.cleanup_temp_filesystem`），而崩溃后重启服务恰恰是最需要这些分段的时刻。
> 两种暂存因此都放在不会被清理的 `user/` 下；
> `H3_SEGMENT_STORE_DIR`（frames）与 `H3_SEGMENT_VIDEO_DIR`（video）可以指向更大的磁盘。

## 二、为什么合并会崩

合并是**一次性预分配整片**：

```
字节数 = 帧数 × 高 × 宽 × 3 × (4 或 2)
```

11446 帧 @ 1280×736：

| 精度 | 需要内存 | 94 GB 机器 |
|---|---|---|
| float32（默认） | 129 GB | 内核直接 OOM kill，没有异常 |
| float16（`H3_MERGED_FP16=1`） | 64 GB | 勉强，但后续编码还要一份 uint8 |

所以 **IMAGE 输出的上限由内存决定，与分段数量无关**。分 4 段还是 64 段，成片都是同一份整片。

## 三、现在的行为

0. 默认就跑 `video` 模式：每段解码后立刻编码成 mp4，内存不随总时长增长，
   **合并这一步不会再有 OOM 的可能**。

1. 只有选了 `frames` / `auto` 才会走整片合并。`auto` 会在采样开始前先估算并打印：

   ```
   [MiniMax H3] auto output mode -> video (11446 planned frames;
   129 GiB as float32, 64 GiB as float16, 90 GiB free)
   ```

2. `frames` 模式合并时先算字节数：
   - float32 装得下 → 正常合并
   - 只有 float16 装得下 → **自动按 float16 合并**并打印说明
   - 都装不下 → 抛 `MemoryError`，**保留暂存目录**，错误信息里带路径

3. 崩溃 / 取消后，暂存目录仍在。`segment_store.adopt(目录)` 可以让新进程重新接管它，`frames()` / `merge_images()` 照常可用。

## 四、救援：把暂存直接编码成 mp4

不重新采样、不占内存（一次只读一段/只拼一个文件）：

```bash
python tools/rescue_segments.py \
  /home/fuyoo/ComfyUI/user/minimax_h3_segment_videos/<run_key> \
  /home/fuyoo/ComfyUI/output/video/rescue.mp4
```

脚本会自动识别两种暂存：

| 目录里有 | 做法 | 峰值内存 |
|---|---|---|
| `segment_*.mp4` | ffmpeg concat 流拷贝，不重编码 | 几乎为 0 |
| `segment_*.pt` | 逐段 `torch.load` → rgb24 管道 → x264 | 约一段（~1 GB） |

`frames` 暂存参数：`--fps 24`（默认）、`--crf 16`、`--preset veryfast`。
11446 帧 720p 大约 3 分钟。

**注意**：音频波形只存在于崩溃的那个进程里，没有落盘，所以这样救回来的是**无声**成片。
需要声音就重跑音轨，或改跑 `video` 模式整体重编（音轨由状态字典携带，正常结束时是封装好的）。

## 五、超长成片的正确路径

| 成片规模 | Output Mode | 说明 |
|---|---|---|
| 任意长度 ≤ 1 分钟 | `video`（默认） | 每段 mp4 拼接，最稳 |
| ≤ 720p × 2 分钟 | `frames` | 需要 IMAGE 做后处理/二采时 |
| 720p × 5~8 分钟 | `video` | `frames` 即便 float16 也要 64 GB |
| 更长 / 更高分辨率 | `video` | 峰值内存与总时长无关 |

`video` 模式把每段编码为 mp4 后拼接，峰值内存与总时长无关；代价是成片已经过一遍
H.264（`crf 18`），要再做二采就得让二采发生在采样之后、编码之前，也就是用 `frames`。

## 六、分段数量

前端时间线输入与后端校验的上限都是 **9999**（`MAX_SEGMENTS`）。
段数只影响采样时间与磁盘占用，不额外占用内存——每段落盘后即释放。
但每段仍必须满足 `5 + 17n` 帧且 ≤ 3592 帧（149.67 秒）。

时间线渲染是 DOM 逐段绘制，几百段以内没有感知差异；上千段建议改用 `video` 模式，
这样磁盘占用和救援成本都低一个量级。
