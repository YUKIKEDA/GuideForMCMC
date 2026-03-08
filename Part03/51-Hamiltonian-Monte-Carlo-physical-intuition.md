# 5.1 ハミルトニアン・モンテカルロの物理的直感

本節では、HMC（Hamiltonian Monte Carlo）の土台となる**ハミルトン力学**の基礎を学びます。物理の言葉で理解することで、なぜ HMC がランダムウォークよりも効率的に事後分布を探索できるのか、その直感が得られます。位相空間、エネルギー保存、体積保存という三つの性質が、MCMC アルゴリズムとしての HMC の設計に直接つながります。

---

## 5.1.1 ハミルトン力学の基礎

### 古典力学からの導入

質点の運動を記述する古典力学には、**ラグランジュ形式**と**ハミルトン形式**があります。HMC では後者を使います。

ハミルトン形式では、系の状態を**位置** $\mathbf{q}$ と**運動量** $\mathbf{p}$ で表し、**ハミルトン関数**（ Hamiltonian）$H(\mathbf{q}, \mathbf{p})$ によって運動方程式が決まります。

### ハミルトン関数

1 次元の場合、質量 $m$ の質点がポテンシャル $U(q)$ の下で運動するとき、
$$H(q, p) = \frac{p^2}{2m} + U(q) = \underbrace{\frac{p^2}{2m}}_{\text{運動エネルギー } K} + \underbrace{U(q)}_{\text{ポテンシャルエネルギー}}$$

- $q$：位置
- $p$：運動量（$p = m \dot{q}$、$\dot{q}$ は速度）
- 第 1 項：運動エネルギー $K(p) = p^2/(2m)$
- 第 2 項：ポテンシャルエネルギー $U(q)$

$d$ 次元では、
$$H(\mathbf{q}, \mathbf{p}) = \frac{1}{2} \mathbf{p}^\top \mathbf{M}^{-1} \mathbf{p} + U(\mathbf{q})$$
とする。$\mathbf{M}$ は質量行列（正定値対称行列）。対角行列 $\mathbf{M} = m\mathbf{I}$ なら $K(\mathbf{p}) = \mathbf{p}^\top \mathbf{p}/(2m)$。

### ハミルトンの運動方程式

ハミルトン関数から、時間発展は次の**正準方程式**で与えられます。

$$\frac{dq_i}{dt} = \frac{\partial H}{\partial p_i}, \quad \frac{dp_i}{dt} = -\frac{\partial H}{\partial q_i}$$

$H = K(p) + U(q)$ で $K$ が $q$ に、$U$ が $p$ に依存しないとき、

$$\frac{dq_i}{dt} = \frac{\partial K}{\partial p_i} = \frac{p_i}{m}, \quad \frac{dp_i}{dt} = -\frac{\partial U}{\partial q_i}$$

つまり、
- 位置の変化：$\dot{\mathbf{q}} = \mathbf{M}^{-1} \mathbf{p}$（運動量に比例）
- 運動量の変化：$\dot{\mathbf{p}} = -\nabla U(\mathbf{q})$（ポテンシャルの勾配による力）

### HMC へのつながり

HMC では、
- **位置 $\mathbf{q}$** をパラメータ $\boldsymbol{\theta}$（事後分布の変数）に対応させる
- **ポテンシャル $U(\mathbf{q})$** を $-\log \pi(\boldsymbol{\theta})$ に対応させる（$\pi$ は目標分布）
- **運動量 $\mathbf{p}$** を補助変数として導入し、運動方程式に従って $(\mathbf{q}, \mathbf{p})$ を時間発展させる

これにより、勾配 $\nabla U$ の情報を使って、事後分布の等高線に沿った効率的な探索が実現されます。詳細は 5.2 節で扱います。

---

## 5.1.2 位相空間とエネルギー保存

### 位相空間（Phase Space）

$(\mathbf{q}, \mathbf{p})$ の組を**位相空間**の点とみなします。$d$ 次元の位置と $d$ 次元の運動量があるので、位相空間は $2d$ 次元です。

運動方程式に従う軌道 $(\mathbf{q}(t), \mathbf{p}(t))$ は、位相空間内の曲線として描けます。

### エネルギー保存則

ハミルトン力学では、$H$ が陽に時間 $t$ に依存しなければ、
$$\frac{dH}{dt} = 0$$
が成り立ち、**全エネルギー $H(\mathbf{q}(t), \mathbf{p}(t))$ は時間によらず一定**です。

証明の概略：
$$\frac{dH}{dt} = \sum_i \left( \frac{\partial H}{\partial q_i} \dot{q}_i + \frac{\partial H}{\partial p_i} \dot{p}_i \right) = \sum_i \left( \frac{\partial H}{\partial q_i} \frac{\partial H}{\partial p_i} - \frac{\partial H}{\partial p_i} \frac{\partial H}{\partial q_i} \right) = 0$$

### 等高線上の運動

エネルギーが保存するため、軌道は**等高線** $H(\mathbf{q}, \mathbf{p}) = E$（定数）上に乗ります。

- 運動エネルギーが大きい（$|\mathbf{p}|$ が大きい）と、位置は速く変化する
- ポテンシャルが急（勾配が大きい）領域では、運動量が大きく変化する
- 谷底（$U$ の最小付近）では、運動量と位置が振動するような軌道になる

### HMC での意味

エネルギー保存により、適切に初期運動量を選べば、軌道は「同じエネルギー面」上を動きます。これが、事後確率の高い領域を離れすぎないようにする一方で、**ランダムウォークと異なり、勾配に沿った方向にまとまった距離を移動できる**理由です。その結果、高次元・相関の強い事後でも効率的な探索が期待できます。

---

## 5.1.3 正準変換と体積保存

###  Liouville の定理

ハミルトン力学では、位相空間の**体積**が時間発展で保存されます。これが **Liouville の定理**です。

正確には、時刻 $t_0$ の領域 $A$ が、運動方程式に従って時刻 $t$ の領域 $A(t)$ に写されるとき、
$$\text{volume}(A(t)) = \text{volume}(A)$$
が成り立ちます。$(\mathbf{q}, \mathbf{p})$ に関する体積要素 $d\mathbf{q} \, d\mathbf{p}$ は不変です。

### 発散ゼロと体積保存

速度場 $(\dot{\mathbf{q}}, \dot{\mathbf{p}})$ の発散がゼロであること、
$$\sum_i \left( \frac{\partial \dot{q}_i}{\partial q_i} + \frac{\partial \dot{p}_i}{\partial p_i} \right) = 0$$
から体積保存が導かれます。正準方程式を使うと、
$$\frac{\partial \dot{q}_i}{\partial q_i} = \frac{\partial^2 H}{\partial q_i \partial p_i}, \quad \frac{\partial \dot{p}_i}{\partial p_i} = -\frac{\partial^2 H}{\partial p_i \partial q_i}$$
となり、クロス項が打ち消して発散が 0 になります。

### 正準変換（Canonical Transformation）

変数変換 $(\mathbf{q}, \mathbf{p}) \mapsto (\mathbf{Q}, \mathbf{P})$ で、新しい変数でもハミルトンの運動方程式の形が保たれるとき、**正準変換**であるといいます。正準変換でも位相空間の体積（正確には、$d\mathbf{q} \, d\mathbf{p}$ と $d\mathbf{Q} \, d\mathbf{P}$ の関係）は保存される性質があります。

### HMC での重要性

1. **受理確率の簡略化**：時間発展が（離散化を除けば）体積保存するため、提案分布のヤコビアンが 1 になり、受理確率が
   $$\alpha = \min(1, \exp(-H(\mathbf{q}^*, \mathbf{p}^*) + H(\mathbf{q}, \mathbf{p})))$$
   というシンプルな形になる（5.2 節）。

2. **数値積分の選び方**：体積を保存する数値解法（**シンプレクティック積分**）を使うと、長時間積分でもエネルギーが系統的にドリフトしにくく、受理率を高く保ちやすい。HMC では **リープフロッグ法**（leapfrog）がよく使われます。

3. **可逆性**：適切な数値解法では、時間を逆向きにすれば元の状態に戻せる。これにより、 detailed balance を満たす MCMC を構築できます。

---

## まとめ：5.1 と 5.2 への架橋

| 概念                  | 物理的意味                                                                                                | HMC での役割                                   |
| --------------------- | --------------------------------------------------------------------------------------------------------- | ---------------------------------------------- |
| ハミルトン関数        | $H = K + U$、運動エネルギーとポテンシャルの和                                                             | 事後分布を $U = -\log \pi$ で表現              |
| 正準方程式            | $\dot{\mathbf{q}} = \partial H/\partial \mathbf{p}$、$\dot{\mathbf{p}} = -\partial H/\partial \mathbf{q}$ | 勾配に沿った trajectory の計算                 |
| エネルギー保存        | $dH/dt = 0$                                                                                               | 同一エネルギー面上の探索                       |
| 体積保存（Liouville） | 位相空間の体積不変                                                                                        | 受理確率の簡略化、シンプレクティック積分の利点 |

5.2 節では、事後分布をポテンシャルエネルギーに、運動量を補助変数に対応させ、リープフロッグ積分とメトロポリス補正を組み合わせた **HMC アルゴリズム**を具体的に学びます。
