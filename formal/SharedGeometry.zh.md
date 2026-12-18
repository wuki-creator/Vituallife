# Wave 与 MagAOP-Cell 共享什么空间？

固定一个训练折，选定同一组读出基因、列顺序、单位和中心。两套完整坐标之间存在保持距离的线性双射。若进一步改变各方向的权重，距离可变，开集仍可相同。若丢弃某些方向，两个原本不同的状态可能变得不可区分。

**共同对象是可观测的基因表达响应。** 本文的 Wave 指 [基因图频谱分支](../fusion/spectrum.py#L25-L63)。它没有时间轴。高斯输入的时间波形、药物剂量曲线和任意神经网络隐藏层都需要另给解码映射，才能参与比较。

[Lean 证明](SharedGeometry.lean) · [512 维数值自检](../fusion/check_geometry.py) · [实验汇总](../fusion/README.md)

## 1　先确认哪两个矩阵在换基

令 $Y\in\mathbb R^{n\times G}$ 表示训练扰动的表达变化，$G=512$。设训练均值为 $\mu$，$Y_c=Y-\mathbf 1\mu^\top$。下文单个样本一律记为列向量 $x=y-\mu$。原代码将多个样本按行排列，等式转置后相同。

- [Wave](../fusion/spectrum.py#L25-L63) 在读出基因上建立有符号图。对称矩阵 $L=I-D^{-1/2}AD^{-1/2}$ 的完整正交特征向量组成 $W$。实际代码在度数上设正下界，将特征值裁剪至 $[0,2]$。
- [MagAOP-Cell 训练器](https://github.com/wuki-creator/AOPscientist/blob/2a2168ce461e9ec7c4500a995bb20ff4dcc2c73a/MagAOP-Cell/magaop_cell/trainer.py#L248-L256) 计算 $Y_c=U\Sigma M^\top$，设置 `full_matrices=True`。代码中的 `U_Y = Vt.T` 就是这里的 $M$。即使 $n<G$，仍有完整的 $G$ 列。零奇异值对应的补空间基一般不唯一。
- $W,M$ 作用在 $G$ 个读出基因上。[核岭回归里的核矩阵](https://github.com/wuki-creator/AOPscientist/blob/2a2168ce461e9ec7c4500a995bb20ff4dcc2c73a/MagAOP-Cell/magaop_cell/model.py#L215-L261) 作用在 $n$ 个训练扰动上。这两个轴不能混用。下面的换基证明也没有把 MagAOP 的通路图、神经分支或门控算法等同于 Wave。

## 2　定理一　完整坐标之间是线性等距同构

有限维实 Hilbert 空间 $H=\mathbb R^G$ 上取 $\langle x,y\rangle=x^\top y$。它的范数诱导欧氏距离 $d(x,y)=\|x-y\|_2$，所有开球生成欧氏拓扑。令

$$
z_W=W^\top x,\qquad z_M=M^\top x,\qquad Q=M^\top W.
$$

**证明。** 由完整正交性，$WW^\top=W^\top W=MM^\top=M^\top M=I$。于是

$$
Qz_W=M^\top WW^\top x=z_M,\qquad
Q^\top Q=W^\top MM^\top W=I,\qquad Q^{-1}=Q^\top .
$$

对任意系数 $u,v$，有 $\langle Qu,Qv\rangle=u^\top Q^\top Qv=u^\top v$。取差得 $\|Qu-Qv\|_2=\|u-v\|_2$。因为 $Q$ 是满射，$Q(B(u,r))=B(Qu,r)$。故 $Q$ 和 $Q^{-1}$ 都连续，任意开集与其像同时为开集。证毕。

**直观例子。** 取 $W=I$，$M$ 为逆时针旋转 $90^\circ$ 的基，$x=(3,4)^\top$。两套坐标分别为 $(3,4)^\top$ 与 $(4,-3)^\top$，长度都是 5。直接把两列数相减会得到一个虚假的差异。

对两个模型各自给出的预测 $\hat x_W,\hat x_M$，真正应比较的是

$$
\|Qz_W(\hat x_W)-z_M(\hat x_M)\|_2=\|\hat x_W-\hat x_M\|_2 .
$$

这说明换基无法消除预测误差。只要两者已经解码回相同的基因顺序，就能直接融合，不能重复应用 $Q$。若各自使用不同均值，换基还须加上平移 $M^\top(\mu_W-\mu_M)$。

Lean 对应 `same_response`、`round_trip`、`preserve_inner`、`preserve_distance`、`same_topology`、`shared_512`、`prediction_gap`、`blend_coordinates`。代码使用 Mathlib 的 [OrthonormalBasis.repr](https://github.com/leanprover-community/mathlib4/blob/v4.24.0/Mathlib/Analysis/InnerProductSpace/PiL2.lean)，以正交基为输入。浮点分解本身没有形式化。

## 3　定理二　加入图惩罚仍生成同一拓扑

对 $\delta=x-y$ 定义

$$
d_L(x,y)=\sqrt{\|\delta\|_2^2+\|L\delta\|_2^2}
=\sqrt{\sum_j(1+\omega_j^2)\,|(W^\top\delta)_j|^2}.
$$

**为什么是度量？** 将 $x$ 嵌入 $(x,Lx)$，在直和 $H\oplus H$ 上取欧氏距离。第一分量保证单射，三角不等式直接继承。$d_L^2$ 是平方距离，本身通常不满足三角不等式。这个度量描述了 Wave 的频率权重，核回归还包含样本核和正则参数。

**谱界的来源。** 设 $A$ 对称，$D_{ii}\geq\sum_j|A_{ij}|$ 且 $D_{ii}>0$。令 $u=D^{-1/2}v$，使用 $2|u_i u_j|\le u_i^2+u_j^2$ 可得

$$
|u^\top A u|\le \tfrac12\sum_{ij}|A_{ij}|(u_i^2+u_j^2)
\le u^\top D u=\|v\|_2^2.
$$

所以 $0\le v^\top Lv\le 2\|v\|_2^2$。取单位特征向量得到 $0\le\omega_j\le2$。若使用代码裁剪后的谱，则用该谱重建 $L$ 即可。

**拓扑证明。** 由正交性，$\|L\delta\|^2\le4\|\delta\|^2$。所以

$$
d\le d_L\le\sqrt5\,d,\qquad
B_d(x,r/\sqrt5)\subseteq B_{d_L}(x,r)\subseteq B_d(x,r).
$$

两类开球可以相互细化，生成相同的开集。距离排序却可能反转。例如在两个谱方向取 $\omega=(0,2)$，比较 $p=(2,0)$ 和 $q=(0,1)$ 到原点的距离。欧氏距离为 $2,1$，图距离为 $2,\sqrt5$。同一拓扑不能保证近邻、PDS 或预测准确率相同。

Lean 的 `bound_of_modes` 从给定谱界和对角化关系推出范数界，`graph_bounds` 和 `graph_topology` 证明平方距离界与开集等价。Lean 在开球包含中使用更小的半径 $r/3$。本节从邻接矩阵推出谱界的推导为纸笔证明。

## 4　定理三　共享表示不等于共享算法

设 $F,G$ 为两套系数坐标上的操作，不要求线性。固定训练上下文，定义 $T_W(x)=WF(W^\top x)$、$T_M(x)=MG(M^\top x)$。则

$$
T_W=T_M\quad\Longleftrightarrow\quad
Q\circ F=G\circ Q .
$$

**证明。** 在左侧等式代入 $x=Wz$，左乘 $M^\top$，得 $QF(z)=G(Qz)$。反向将 $z=W^\top x$ 代入，左乘 $M$ 即得。Lean 对应 `equal_iff_intertwine`。

若 $F,G$ 为对角滤波，增益分别为 $f_j,g_i$，条件化为 $(f_j-g_i)Q_{ij}=0$。只要 $Q_{ij}\ne0$ 对应的增益有一处不同，两个操作就不可能对所有输入相等。反过来，同一常数增益自动满足条件。这个判据只比较定义在同一响应空间上的操作。对从扰动特征到表达变化的完整预测器，还必须对每个共同输入逐点验证输出相等。

两者确实也有一类相同的计算。固定一个正半定核 $K$ 和一个频段，岭回归都用到 $(K+\rho I)^{-1}$。Wave 取 $\rho_j=\lambda(1+\omega_j^2)$，MagAOP 的核分支按频段用留一验证选择参数。不同的核、不同的增益和额外的神经分支都可能产生不同预测。不能据此断言两者的再生核 Hilbert 空间相同。

## 5　定理四　隐藏状态通常只能得到伪度量

让两个模型的内部状态集合为 $Z_W,Z_M$。固定上下文以及读出面板，分别给出解码器 $f_W,f_M$，将输出对齐到 $H$。在带模型标签的不交并 $Z=Z_W\sqcup Z_M$ 上，合并为一个映射 $f:Z\to H$，定义

$$
d_f(s,t)=\|f(s)-f(t)\|_2.
$$

非负、对称和三角不等式都从 $H$ 继承。唯一可能缺失的是分离性。因为 $d_f(s,t)=0\iff f(s)=f(t)$，故 $d_f$ 是度量当且仅当 $f$ 单射。即使两个分支都各自可逆，两种带标签的编码也可能描述同一响应。

**反例。** 若只读出第一个坐标，$(0,0)$ 和 $(0,1)$ 之间的读出距离为零。丢弃有信息的频率、只保留功率、只测部分基因，都可能让不同的潜在状态无法区分。若每个样本使用不同掩码，还需先统一面板才可将这些距离当作一个共同度量。

**构造。** 定义 $s\sim t\iff f(s)=f(t)$，并设 $\bar f([s])=f(s)$。由等价关系的定义，该映射与代表元无关且单射。于是

$$
\bar d([s],[t])=\|\bar f([s])-\bar f([t])\|_2
$$

是商集上的真度量，$\bar f$ 将其等距映到 $f(Z)\subseteq H$。如果两套完整系数可任取，像就是整个 $H$。若只允许实际模型能生成的响应，像可能更小。这里赋予商集的是像空间诱导的度量拓扑。要与某种预先给定的潜空间商拓扑一致，还需证明相应的商映射条件。

Lean 对应 `separates_iff`、`masked_collision`、`observed_injective` 和度量构造 `observationMetric`。如要把时间波形纳入这个商集，必须指定并验证由波形到同一基因面板的解码器。本文没有假设存在可逆的生物解码器。

## 6　定理五　什么时候融合真的有用？

设 $m$ 为 MagAOP 预测，$w$ 为 Wave 预测，$y$ 为真值。令 $r=y-m$ 为原模型还没解释的残差，$d=w-m$ 为融合引入的方向。权重 $a>0$ 时，预测为 $m+ad$。由实内积的双线性，

$$
\|r-ad\|^2-\|r\|^2=a^2\|d\|^2-2a\langle r,d\rangle.
$$

因此

$$
\|y-(m+ad)\|^2<\|y-m\|^2
\iff 2\langle r,d\rangle>a\|d\|^2 .
$$

Lean 对应 `loss_expansion`、`blend_improves_iff`。这是对**给定数据和权重**的充要条件。若 $d=0$，没有任何改变。若 $d\ne0$，存在某个改善平方误差的正权重当且仅当 $\langle r,d\rangle>0$。对平方误差配方可得

$$
a^*=\operatorname{clip}_{[0,1]}\frac{\langle r,d\rangle}{\|d\|^2}.
$$

[融合代码](../fusion/spectrum.py#L66-L76) 将校准集上所有未掩码的位置展平成同一向量进行计算。分母极小时回退到零。配方和截断这一步为纸笔推论。该最优性不能从校准集直接推广到新测试样本，也不保证 cPCC 或 PDS 提高。

例如 $m=(0,0)$，$w=(1,2)$，$y=(0,1)$，则 $\langle r,d\rangle=2$，$\|d\|^2=5$。取 $a=0.4$ 时平方误差从 1 降至 0.2，取 $a=1$ 却增至 2。方向对了，步长仍然重要。

## 7　可复核的范围

| 层次 | 已验证的范围 |
|---|---|
| 实数形式化 | [Lean 4.24.0 检查记录](https://github.com/wuki-creator/Vituallife/actions/runs/50218596567) 覆盖 17 个定理以及商集度量的构造，未使用 `sorry` 或自定义公理。 |
| 数值自检 | `python fusion/check_geometry.py` 对 73 行、512 列的固定随机输入调用实际图分解函数与完整 SVD，检查正交性、坐标往返、内积、距离和融合公式。数值误差依平台而异。 |
| 实际预测 | [1,628 个靶点的比较](../fusion/results/paired.csv) 中，跨细胞系的融合 cPCC 变化为 +0.00101，条件配对 95% 区间为 [−0.00074, 0.00283]。这与几何定理相容。 |
| 生物解释 | 共享基因表达读出不能证明存在相同的细胞动力学、意识机制、物理波函数或因果通路。 |

### 在 Linux 上重跑 Lean

使用已安装 Elan 和 Git 的环境，从 Vituallife 仓库根目录运行。Mathlib 固定到与仓库 `lean-toolchain` 匹配的版本。完整的自动检查见 [工作流](../.github/workflows/geometry.yml)。

```sh
proof="$PWD/formal/SharedGeometry.lean"
work="$(mktemp -d)"
git clone --depth 1 --branch v4.24.0 https://github.com/leanprover-community/mathlib4.git "$work/mathlib"
cd "$work/mathlib"
test "$(git rev-parse HEAD)" = f897ebcf72cd16f89ab4577d0c826cd14afaafc7
elan toolchain install "$(cat lean-toolchain)"
lake exe cache get Mathlib.Analysis.InnerProductSpace.PiL2 Mathlib.Analysis.InnerProductSpace.LinearMap Mathlib.Tactic.Linarith Mathlib.Tactic.Ring
lake env lean -DwarningAsError=true "$proof"
```
