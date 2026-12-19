# BONES-SEED 重定向工作流程

这份文档记录本仓库把 BONES-SEED 人体动作重定向到一款人形机器人、并筛出可训练数据的完整做法。它是在 EngineAI T800 Pro
上做出来的，对 roto 支持的任何机器人都适用（宇树 G1、智元 A3 等）。

英文的逐项说明和 T800 Pro 的实测数字在 [assets/t800pro/README.md](../assets/t800pro/README.md)。

## 一、流程总览

| 阶段 | 做什么 | 工具 | 耗时（128 核） |
|---|---|---|---|
| 准备 | 下载数据、生成人体模型 | `roto prepare` | 一次性 |
| 接入机器人 | 资产目录、绑定、下半身高度校准 | `bind_robot.py`、`fit_robot_height.py`、`scan_height_ratio.sh` | 约 1 小时 |
| 一键流程 | 筛选、重定向、补算、汇总、贴地、物理检查、训练清单 | `bones_seed_pipeline.sh` | 主集约半天 |
| 人工检查 | 每种动作看一段，标记要排除的 | `review_gallery.py`、`render_clip.py` | 看的人决定 |

最终产物是两样东西：一个目录（贴地修正后的轨迹）和一个清单（其中可以用来训练的片段）。

## 二、一次性准备

在仓库目录下执行。服务器如果加载了 ROS，先 `unset PYTHONPATH`。

```
uv sync
uv sync --group prepare
uv run roto prepare --bones-seed ~/bones_seed
```

BONES-SEED 需要这几部分，放在 `~/bones_seed` 下：

- `soma_shapes/`：人体模型参数，`roto prepare` 用。
- `soma_uniform/bvh/`：人体动作，142,220 段（解压 `soma_uniform.tar.gz`）。
- `metadata/seed_metadata_v004.csv`：每段动作的文字描述和道具标注，筛选用。

Hugging Face 令牌只在服务器终端里输入。代理是 `socks://` 时 `hf` 会报错，改用
`http_proxy` 和 `https_proxy` 指向同一端口。

## 三、接入一款机器人

### roto 自带的机器人（G1、A3）

它们已经绑定到 BONES-SEED 的人体模型。校准会改写资产目录里的 `soma_targets.npz`，所以先复制一份，不动原件：

```
cp -r assets/unitree_g1 assets/g1_lower
```

### 自己的机器人

需要一个资产目录：MJCF、网格、碰撞体、`retarget_slots.npz`、`soma_targets.npz`。T800 Pro 的做法见
[assets/t800pro/README.md](../assets/t800pro/README.md) 的 Rebuild 一节。绑定用的对应网络从随机初值训练，左右不对称，
种子不同结果不同：T800 Pro 试了种子 0 到 4，各跑 100 段比较后选了种子 4。

### 下半身高度校准

roto 默认按"机器人身高 / 人身高"缩放源动作。腿长比例和人不一样的机器人，这样缩放后脚抬不起来、膝盖一直弯着。
本流程以下半身为准：让腿和脚的跟踪点对齐，接受头和躯干的目标偏高。

1. 看腿脚拟合给出的比例（只打印，不改文件）：

```
uv run python tools/fit_robot_height.py assets/g1_lower ~/.cache/roto/soma_rig.npz --parts lower --dry-run
```

2. 在这个比例附近扫几个值，各跑 50 段真实动作：

```
tools/scan_height_ratio.sh assets/g1_lower stems_main.txt lower
```

`lower` 表示自动取拟合值 F，扫 F−0.02、F−0.01、F、F+0.01；也可以直接写比例，例如 `1.06 1.08 1.10`。

3. 读结果表，选一个比例。比例越大，迈步时脚抬得越高、摆动脚越不容易贴地掠过（`ground_slip_p95` 变小），
   但站立时脚离地越多（`hover_mm` 变大）。T800 Pro 的拟合值是 1.105，最后选了 1.095。

4. 把选定的比例写进绑定：

```
uv run python tools/fit_robot_height.py assets/g1_lower ~/.cache/roto/soma_rig.npz --ratio 1.00
```

每次重新绑定之后都要重新设一次比例。

## 四、一键流程

```
tmux new -s g1
tools/bones_seed_pipeline.sh assets/g1_lower g1 both
```

三个参数：机器人（名字或资产目录）、这次运行的名字、要跑的清单（`main`、`floor` 或 `both`）。
全部结果写在 `runs/<名字>/` 下。中断后重新执行同一条命令即可续跑。

环境变量：`BONES_SEED`（默认 `~/bones_seed`）、`WORKERS`（默认核数减 8）。

它依次执行九步：

| 步 | 工具 | 作用 |
|---|---|---|
| 1 | `select_stems.py` | 按动作名和元数据分成主集、地面集、排除三份清单 |
| 2 | `roto run` | 逐段重定向 |
| 3 | `resolve_stopped.py` | 用完 30 次迭代的片段，放宽到 300 次补算 |
| 4 | `summarize_run.py` | 求解状态、质量标记、关节顶限位的比例 |
| 5 | `ground_clips.py` | 把悬浮的片段贴回地面，写到新目录 |
| 6 | `contact_check.py` | 查悬空站立、膝盖和手着地 |
| 7 | `support_check.py` | 查双脚撑不住的姿势（零力矩点） |
| 8 | `train_stems.py` | 生成训练清单 |
| 9 | `side_balance.py` | 用动作和镜像成对比较左右关节 |

三份清单的含义：

- **主集**：平地、只靠双脚的动作，约占 87%。
- **地面集**：平地，但膝盖、手或躯干着地（坐地、跪、爬、躺、翻滚），约占 8%。同样重定向，单独存放。
- **排除**：源动作依赖数据里没有记录的物体（椅子、箱子、楼梯、梯子、墙、拐杖），约占 5%。平地上重定向出来是悬空的，不能用。

训练清单在主集上去掉三类片段：没有完全收敛的、膝盖着地超过 1 秒的、重心落在脚印外 10 cm 并保持 1 秒以上的。
地面集只去掉没有收敛的。

## 五、产物

```
runs/<名字>/
  stems_main.txt  stems_floor.txt  stems_excluded.txt   三份清单
  out_main/            roto 的原始结果，保留不动
  out_main_grounded/   贴地修正后的轨迹：训练用这个目录
  stems_main_train.txt 其中可以训练的片段：训练用这个清单
  out_floor/ out_floor_grounded/ stems_floor_train.txt   地面集的对应三样
  reports/             各步的文字报告和逐段表格
```

每个 `.npz` 里是 30 帧每秒的 `qpos`（根位置、根四元数、各关节角）和 `joint_names`。

## 五之二、转成 MimicLite 的训练格式

MimicLite 读 any4hdmi 格式：一个 `manifest.json` 加每段一个只含 `qpos` 的 `.npz`。

```
R=runs/g1
G1_XML=~/g1_xmls/g1-mode_13_15.xml
uv run python tools/to_any4hdmi.py $R/out_main_grounded $R/any4hdmi_main $R/stems_main_train.txt \
    --name roto_g1 --robot assets/g1_lower --mjcf hf://elijahgalahad/g1_xmls@main/g1-mode_13_15.xml \
    --target-mjcf $G1_XML
```

`G1_XML` 是 MimicLite 的 G1 模型文件在本机的位置（上面的路径是示例，按实际下载位置改）。

`--mjcf` 是训练时加载的机器人模型。`--target-mjcf` 给出这个模型的本地副本，工具先核对两边关节的名字和顺序
（不一致就停下），再统计有多少帧超出对方的关节范围。roto 的 G1 和 any4hdmi 的 G1 关节名、顺序相同（29 个）。

## 五之三、打包 MimicLite 的 G1 完整训练数据

MimicLite 的 G1 正式配置（`cfg/task/motion/g1/mixture.yaml`）混合了十项数据，其中 BONES-SEED 占两项
（整份 0.3，单腿平衡子集 0.1），其余八项是它公开在 Hugging Face 上的 G1 数据集。下面一条命令把八项公开数据下载
到本地，把 BONES-SEED 换成 roto 的结果，并生成对应的训练配置：

```
tools/package_mimiclite_g1.sh g1 ~/mimiclite_g1_roto
```

先设好访问 Hugging Face 的代理。产物：

```
~/mimiclite_g1_roto/
  datasets/roto_bones_seed/   roto 的 BONES-SEED，含 views/strict_one_leg.txt
  datasets/lafan/ 100style/ ground-motions/ amass-hard/ extreme-motions/ extreme-demo/
           high-dynamic-sequences/ real-pico/
  g1_xmls/                    MimicLite 的 G1 模型
  mixture_roto.yaml           训练配置，里面是本机绝对路径
  PACKAGE.md                  每项的权重、段数、时长，以及缺了哪些
```

- 单腿子集 `strict_one_leg` 是按我们自己的定义生成的（有脚着地的帧里九成以上只有一只脚着地，且连续 1 秒以上）。
  MimicLite 原来那份子集的生成方法没有公开，所以这是替代品，不是同一份清单。
- 下不下来的数据集会在 `PACKAGE.md` 里标出，并在配置里注释掉；训练时权重会在剩下的项之间重新归一。
- 下载失败时，脚本会打印下载工具给出的最后一行原因，完整输出在 `download.log`。脚本开头会打印用的是哪个下载工具、
  代理是什么。没有 `hf` 命令时，它用 `uv` 临时取一个。
- 脚本可以重跑：已经转换好的 roto 数据和已经下好的数据集不会重做，只补缺的。
- 配置里写的是绝对路径。整个目录搬到别处或别的机器后，在包目录里执行 `python3 mimiclite_mixture.py .` 重新生成；
  这个工具已经复制在包里，只需要 Python，不需要本仓库。
- 加 `TAR=1` 会在最后打一个 `.tar` 包并写出它的 sha256，用来搬到训练机器。到了那边先核对 sha256，解包，再执行
  上一条重新生成配置。
- 用法：把 `mixture_roto.yaml` 复制到训练框架的 `projects/mimic-lite/cfg/task/motion/g1/`，训练时选
  `task/motion=g1/mixture_roto`。

### 不训练，先检查数据

`tools/check_any4hdmi.py` 只读文件，不启动训练。它需要 numpy，有 mujoco 和模型文件时多查关节范围和高度。包搬到
训练机器后，用训练环境的 Python 运行（仓库不在那台机器上时，单独取这一个文件即可）：

```
uv --project venv/mjlab run python check_any4hdmi.py ~/mimiclite_g1_roto
```

每个数据集一行：清单里的段数和实际文件数、帧率、关节名是否和第一个数据集相同、抽查的段里读不出或形状不对的
个数、根四元数的模长误差、根高度、根的水平速度、超出关节范围的帧的比例、最低的身体原点高度、估计的总时长。
同一个机器人的数据集逐行对比：哪一行的根高度、最低点高度或速度明显偏离其他行，就说明单位、坐标系或模型不一致。
视图文件里指向不存在文件的行也会列出。

### 各数据集的关节活动范围，有没有被限位截断

用收窄了关节限位的模型做重定向，会在结果里留下痕迹：某个关节的最小（或最大）角度正好等于那个限位，并且有很多帧
堆在这个角度上。`tools/joint_range_any4hdmi.py` 读每个数据集的全部帧，按关节报告最小、最大角度，贴着极值的帧
占多少、涉及多少段，最后列出所有"堆在极值上"的关节：

```
uv --project venv/mjlab run python joint_range_any4hdmi.py ~/mimiclite_g1_roto
```

默认给髋俯仰和肩偏航各出一张表，`--joints` 用正则换成别的关节。只有几段动作的小数据集，结论不可靠。
`--outside "hip_pitch:-90:999"` 这样的参数（可以给多个）统计每个数据集里超出某个区间的帧和段各有多少；
超出的段不多于 20 个时会列出文件名，用来找个别异常的片段。

### 两种重定向在关节角上差多少（不需要成对数据）

机器人的关节比人体姿态能确定的多时，两种重定向方法会给出不同的关节角：手臂的扭转可以放在肩偏航上，也可以放在
腕横滚上。用一种方法的数据训练、用另一种方法的参考驱动，策略看到的关节角就来自另一个分布。
`tools/joint_stats_any4hdmi.py` 从每个数据集抽一批片段，统一重采样到 30 帧后，按关节报告均值、标准差、
1 % 和 99 % 分位、平均角速度、抖动（角度减去 5 帧滑动平均后的均方根）和贴近限位的帧的比例：

```
uv --project venv/mjlab run python joint_stats_any4hdmi.py /data1/user/mimiclite_g1_roto --joints "wrist|shoulder_yaw|elbow"
```

同一种方法做出来的数据集，同一个关节的均值和标准差大致接近；某个数据集的均值偏到别处、用到的范围更宽或抖动
更大，说明它的解法不同。各数据集的动作内容本来就不一样，小的差别不说明问题。

### 重定向结果左右对称吗（镜像成对检查）

BONES-SEED 的每段动作都有一份镜像版本（文件名以 `_M` 结尾）。重定向如果对左右两侧一视同仁，镜像片段的右关节
应当逐帧等于原片段的左关节（横滚、偏航取相反数）。`tools/mirror_balance_any4hdmi.py` 抽一批成对的片段逐帧比较，
按关节报告偏差的均值（`bias`）和均方根（`rms`）：

```
uv --project venv/mjlab run python mirror_balance_any4hdmi.py /data1/user/mimiclite_g1_roto/datasets/roto_bones_seed
```

`bias` 接近 0 是对称的；偏出十几度，说明同一个姿态两侧被解成了不同的角度，原因是绑定（人体表面点到机器人表面
的对应）或求解不对称，用这份数据训练的策略会把这个偏差学进去。`rms` 大而 `bias` 小，只是同一动作两次求解之间的
散布，手臂这种有冗余的部位会这样。它和 `side_balance.py` 回答的是同一个问题，区别是这个工具读转换后的数据集，
不需要 `roto run` 的原始输出。

### 手臂左右不对称的来源和临时修法

G1 的 BONES-SEED 结果里，腿的镜像偏差在 1° 左右，手臂越往末端越大：肘约 6°，腕横滚约 7°，腕偏航约 29°，
几乎每一对片段都有。原因在绑定：426 个表面点里每侧手臂只有 23 个带位置约束（前臂 8 个、手 15 个），而且左右
两侧落在的连杆不同（左前臂的点一半在前臂连杆上，右前臂的点没有一个在前臂连杆上）。腿每侧有 75 个点，连杆又大，
所以不受影响。

彻底的修法是把绑定做成左右镜像后重新重定向。在那之前，`tools/mirror_arms_any4hdmi.py` 可以直接在转换好的数据集
上处理：镜像片段的左臂和原片段的右臂是同一条人的手臂，只是用左侧的绑定解出来的，所以把每一对片段的右臂换成
对方左臂的镜像，两条手臂就都用左侧的解：

```
uv --project venv/mjlab run python mirror_arms_any4hdmi.py 数据集目录 新数据集目录 --drop-unpaired
```

前提是成对片段的躯干互为镜像（`mirror_balance_any4hdmi.py` 也会打印腰关节那几行，均方根应只有几度）。它不重新
检查换过来的手臂和身体有没有碰撞。没有镜像搭档的片段用 `--drop-unpaired` 去掉。

### 髋关节绕到另一组解（姿态检查）

三个转轴的髋关节，同一个大腿方向有两组角度可以到达：正常的一组，以及横滚和偏航都转过去很多的一组。机器人的关节
限位够宽时（G1 的髋俯仰到 +165°、髋横滚到 170°），求解器在深蹲里可能滑进第二组并留在那里。这种片段其他检查
全都通过：不穿地、不超限位、脚能支撑。G1 的 BONES-SEED 结果里，122,535 段中有 5 段是这样，都是同一天的蹲姿动作。

`tools/pose_check.py` 按机器人自己的规则文件 `pose_limits.txt`（每行 `正则 下限 上限`，单位度，`-` 表示不限）找出
这些片段。它先打印每个有规则的关节在整批数据里的最小、最大角度和最极端的几段，规则就是照着这个定的。流水线的
第 7b 步在机器人资产目录里有 `pose_limits.txt` 时自动执行，查出的片段不进训练清单；资产目录是另外拷出来的
（比如 `assets/g1_lower`）时，用 `POSE_LIMITS=assets/unitree_g1/pose_limits.txt` 指定。仓库里目前只有 G1 的规则；
T800 Pro 的髋偏航限位到 223°，同样可能出现，规则要先看它的分布再定。

已经打好的包不用重做：`tools/drop_from_any4hdmi.py 数据集目录 片段...` 删掉指定片段，同时更新清单文件和视图。

## 六、人工检查

规则筛不出元数据没记录的支撑。每种动作渲染最可疑的一段，在网页上过一遍：

```
N=g1
R=runs/$N
B=~/bones_seed/soma_uniform/bvh
uv run python tools/review_gallery.py pick $R/stems_main_train.txt --support $R/reports/main_support.csv > $R/stems_gallery.txt
MUJOCO_GL=egl uv run --with pyopengl --with imageio-ffmpeg python tools/render_clip.py $R/out_main_grounded \
    --robot assets/g1_lower --stems $R/stems_gallery.txt --bvh-root $B --video-dir $R/gallery \
    --size 640x360 --tile 320 --crf 28 --workers 16
uv run python tools/review_gallery.py html $R/gallery $R/stems_main_train.txt --support $R/reports/main_support.csv
(cd $R/gallery && python3 -m http.server 8000)
```

浏览器打开 `http://<服务器地址>:8000`。页面按"重心落在脚外的帧比例"排序，点"排除"或"地面集"打标记，最后保存成
`exclude_motions.txt` 和 `floor_motions.txt`，放进 `assets/t800pro/bones_seed/`，再重跑一键流程（已算好的不会重算）。

看脚部细节用贴地视角：`--distance 1.6 --elevation 0 --look-z 0.1 --offset 0 --slow 2`。

## 七、报告怎么读

| 报告 | 看什么 | T800 Pro 主集的数值 |
|---|---|---|
| `main_summary.txt` | `status` 全部 ok；硬约束违反量为 0 或接近 0 | 123,240 段全部求解，98.2% 无标记 |
| | `stop`：没有完全收敛的片段 | 0.3%，集中在双手贴身的动作 |
| | 关节在限位上的帧比例 | 腕俯仰 8.4% 和 4.1%，其余低于 3% |
| `main_ground.txt` | 被下移的片段数；修正后最低离地不小于 0 | 下移超过 2 cm 的 4,090 段，无穿地 |
| `main_contact.txt` | 修正后仍悬空的片段应接近 0；膝盖着地的片段 | 悬空 4,099 → 29；膝盖着地 79 |
| `main_support.txt` | 重心长时间在脚外的动作 | 持续 1 秒以上 2,113 段 |
| `main_side.txt` | 左右关节平均角度的差 | 腿差不到 1.5°，前臂扭转和腕约 8° |

几条判读经验：

- 快走、跑、街舞有四到五成的帧重心在脚印外，但每次只有 0.1 到 0.3 秒，这是正常的动态运动，不用处理。
  要处理的是持续 1 秒以上的静态失衡。
- `ground_slip_cms_p95` 大不等于支撑脚打滑，它把离地 5 mm 以内的表面都算作贴地；支撑脚是否打滑看 `slip_cms`。
- `source_floor` 标记大多是单腿跳这类"有一只脚从不落地"的动作，不是支撑问题。
- 元数据的 `content_props` 和 `content_body_position` 两列不能单独相信：仰卧的动作可能标着 standing。
- 同一个动作名下的片段不一定一样：505 段里可能只有 5 段站在箱子上。按片段计数的检查（第 6、7 步）才查得到。

## 八、已知局限

- roto 只约束站立脚不沿地面滑动，不约束它踩在地面上，所以需要第 5 步的贴地修正。
- 输出是运动学轨迹，没有做过物理仿真。动力学上是否做得出来，要到训练时才知道。
- 下半身优先的比例让上半身目标偏高。手臂高举并保持的姿势容易失衡，第 8 步会去掉其中最严重的。
- 支撑检查按质点模型算零力矩点，忽略了角动量，有几厘米误差，所以用了 10 cm 的余量。
- 没有元数据标注、描述里也没有相关词的片段，只能靠物理检查和人工过目。

## 九、和 SONIC 的关系

SONIC 用的也是 BONES-SEED，但取的是数据集里现成的 G1 轨迹，并按 40 个关键词过滤，保留约 129,800 段（91%）。
本流程在名字层面覆盖了它的全部排除项，另外多排除了约 1,070 段支撑动作，并把约 5,950 段地面动作单独存放。

## 十、操作上踩过的坑

- 命令里不要保留 `<...>` 这样的占位符，bash 会把它当成重定向。
- `git pull` 报绑定文件冲突时，先 `git checkout -- assets/<机器人>/retarget_slots.npz assets/<机器人>/soma_targets.npz`。
  自己的绑定另存一份在仓库目录之外或 `bindings/` 下。
- `git pull` 报 TLS 中断时重试，或 `git -c http.proxy=http://127.0.0.1:7897 pull`。
- 长时间的命令放在 `tmux` 里跑。
- 汇总类命令的输出重定向到文件再看，不要直接接 `head`：管道提前关闭会让命令中途退出，表格写不出来。

## 十一、T800 Pro 的记录

- 绑定：BONES-SEED 人体模型，种子 4，比例 1.095（腿脚拟合 1.105）。
- 腕关节速度上限 7 rad/s（上游 URDF 是 1 rad/s）。
- 主集：123,106 段，求解约 14.5 小时；训练清单 120,530 段。
- 这次运行在流程脚本写成之前，目录是旧布局：`out_t800pro`（原始）、`out_t800pro_grounded`（训练用）、
  仓库根目录下的 `stems_train.txt`。以后的运行都在 `runs/` 下。
