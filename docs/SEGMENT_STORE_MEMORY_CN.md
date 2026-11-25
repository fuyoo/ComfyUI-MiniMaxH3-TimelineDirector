# 分段暂存与成片合并（内存说明 / 崩溃救援）

适用节点：`MiniMax H3 Finite Segment Sampler`（时间线分段、逐段采样）。

## 一、每一段存在哪里

每段解码完成后立刻落盘，不进 ComfyUI 的执行缓存：

```
ComfyUI/user/minimax_h3_finite_segments/<run_key>/segment_0000.pt
                                                 segment_0001.pt
                                                 ...
```

- `<run_key>` 是每次排队的随机 uuid，目录名就是 key
- 文件名编号即播放顺序
- 内容是 `[帧, 高, 宽, 3]` 的 **float16** 张量（`H3_SEGMENT_STORE_FP32=1` 可改 float32）
- 合并成功后程序自动删除整个目录
- 崩溃残留的目录会在 **12 小时**后、且下一次新任务启动时被清理；`_MAX_RUNS` 只约束活着的 run

体积估算：720p × 3 通道 × float16 ≈ **每帧 5.6 MB**。477 秒（11446 帧）约 61 GB。

> **为什么不放在 `temp/`**：ComfyUI 每次启动都会整个 `shutil.rmtree` 掉 temp 目录
> （`app.assets.lifecycle.cleanup_temp_filesystem`），而崩溃后重启服务恰恰是最需要这些分段的时刻。
> 暂存因此放在不会被清理的 `user/` 下；`H3_SEGMENT_STORE_DIR` 可以把它指向更大的磁盘。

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

1. 采样开始前，Sampler 打印这一条的预估：

   ```
   [MiniMax H3] 11446 frames at 1280x736 need 129 GiB as float32 or 64 GiB as
   float16, but only 90 GiB is free. Assembly will refuse rather than be
   OOM-killed; ...
   ```

2. 合并时先算字节数：
   - float32 装得下 → 正常合并
   - 只有 float16 装得下 → **自动按 float16 合并**并打印说明
   - 都装不下 → 抛 `MemoryError`，**保留暂存目录**，错误信息里带路径

3. 崩溃 / 取消后，暂存目录仍在。`segment_store.adopt(目录)` 可以让新进程重新接管它，`frames()` / `merge_images()` 照常可用。

## 四、救援：把暂存直接编码成 mp4

不重新采样、不占内存（一次只读一段）：

```bash
python tools/rescue_segments.py \
  /home/fuyoo/ComfyUI/user/minimax_h3_finite_segments/<run_key> \
  /home/fuyoo/ComfyUI/output/video/rescue.mp4
```

参数：`--fps 24`（默认）、`--crf 16`、`--preset veryfast`。峰值内存约等于一段（~1 GB），
11446 帧 720p 大约 3 分钟。

**注意**：音频波形只存在于崩溃的那个进程里，没有落盘，所以这样救回来的是**无声**成片。
需要声音就重跑音轨，或用低内存采样器整体重编。

## 五、超长成片的正确路径

IMAGE 输出必须整片驻留内存，因此：

| 成片规模 | 建议 |
|---|---|
| ≤ 720p × 2 分钟 | 有限分段采样，正常跑 |
| 720p × 5~8 分钟 | 有限分段采样（自动 float16）或低内存采样器 |
| 更长 / 更高分辨率 | `MiniMax H3 Low-Memory Segment Video Sampler`（每段编成 mp4，直接输出 `VIDEO`） |

低内存采样器把每段编码为临时 mp4，最后拼接，峰值内存与总时长无关。

## 六、分段数量

前端时间线输入与后端校验的上限都是 **9999**（`MAX_SEGMENTS`）。
段数只影响采样时间与磁盘占用，不额外占用内存——每段落盘后即释放。
但每段仍必须满足 `5 + 17n` 帧且 ≤ 3592 帧（149.67 秒）。

时间线渲染是 DOM 逐段绘制，几百段以内没有感知差异，上千段建议改用低内存模式分段跑。
