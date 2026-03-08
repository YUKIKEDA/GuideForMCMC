# 13.4 近似ベイズ計算（ABC）

本節では、**近似ベイズ計算**（Approximate Bayesian Computation, ABC）を学びます。尤度が計算困難な場合の代替としての ABC、その基本アルゴリズム、そして MCMC と組み合わせた MCMC-ABC を扱います。本ガイドで学んだ MCMC の枠組みが、尤度なしの状況でどう拡張されるかを理解します。

---

## 13.4.1 尤度が計算困難な場合の代替

### 尤度が使えない状況

標準的なベイズ推定では、**尤度** $p(\mathbf{y} \mid \boldsymbol{\theta})$ が計算可能であると仮定します。しかし、次のような状況では尤度が**計算困難**または**陽に書けない**ことがあります。

| 状況                       | 例                                                                                                                           |
| -------------------------- | ---------------------------------------------------------------------------------------------------------------------------- |
| **シミュレーションモデル** | 複雑な物理・生態・疫学モデル。$\boldsymbol{\theta}$ から $\mathbf{y}$ をシミュレートすることはできるが、尤度の式が得られない |
| **複雑な確率過程**         | 組み合わせ爆発や積分が解析的に求まらないモデル                                                                               |
| **暗黙的なモデル**         | データ生成の手続きは定義できるが、確率密度を閉形式で書けない                                                                 |

このような場合、従来の MCMC（尤度の比で受理判定する MH など）はそのまま使えません。

### ABC の考え方

**ABC** は、**尤度を直接計算せず**、次の原理に基づきます。

- **シミュレーション**：$\boldsymbol{\theta}$ が与えられたとき、モデルから $\mathbf{y}_{\text{sim}}$ を生成することはできる
- **データの近さ**：観測 $\mathbf{y}_{\text{obs}}$ とシミュレートされた $\mathbf{y}_{\text{sim}}$ が「十分近い」とき、その $\boldsymbol{\theta}$ を事後のサンプルとして受け入れる
- **要約統計量**：データ全体を比較する代わりに、**要約統計量** $S(\mathbf{y})$ を用い、$S(\mathbf{y}_{\text{obs}})$ と $S(\mathbf{y}_{\text{sim}})$ の距離が閾値 $\varepsilon$ 以下なら受理する

このように、尤度の代わりに「シミュレーション」と「距離」を用いることで、尤度が計算できなくても事後分布を**近似**できます。

---

## 13.4.2 ABC の基本アルゴリズム

### Rejection ABC（棄却 ABC）

最もシンプルな ABC アルゴリズムです。

1. 事前から $\boldsymbol{\theta} \sim p(\boldsymbol{\theta})$ をサンプリング
2. $\boldsymbol{\theta}$ に基づき、モデルから $\mathbf{y}_{\text{sim}} \sim p(\cdot \mid \boldsymbol{\theta})$ をシミュレート
3. 距離 $d(S(\mathbf{y}_{\text{obs}}), S(\mathbf{y}_{\text{sim}})) \leq \varepsilon$ なら $\boldsymbol{\theta}$ を受理、否則棄却
4. 1–3 を繰り返し、十分な受理サンプルが得られるまで行う

**出力**：受理された $\boldsymbol{\theta}$ は、$\varepsilon$ が小さいとき、$p(\boldsymbol{\theta} \mid S(\mathbf{y}) = S(\mathbf{y}_{\text{obs}}))$ の近似サンプルとなる。

### 距離と閾値

- **距離**：ユークリッド距離 $d(S_1, S_2) = \|S_1 - S_2\|$ がよく使われる
- **閾値 $\varepsilon$**：小さいほど近似は正確だが、受理率が下がり計算コストが増える。大きいと受理率は上がるが、近似の精度は落ちる
- **要約統計量 $S$**：十分統計量であれば、情報を失わない。十分でない場合、ABC の事後は真の事後 $p(\boldsymbol{\theta} \mid \mathbf{y}_{\text{obs}})$ と異なりうる

### 重み付き ABC

- 距離に応じた**重み**を付け、連続的な「近さ」を反映する方法
- 例：$w \propto K(d / \varepsilon)$（$K$ はカーネル関数）。距離が小さいほど重みが大きい

### 逐次 ABC（SMC-ABC）

- **逐次モンテカルロ**（13.2）の考え方を ABC に適用
- 閾値の系列 $\varepsilon_1 > \varepsilon_2 > \cdots > \varepsilon_T$ を考え、段階的に閾値を厳しくしていく
- 各段階で粒子を重みづけ・リサンプリングし、効率的にサンプルを得る

---

## 13.4.3 MCMC-ABC

### 動機

Rejection ABC は、事前から無作為に $\boldsymbol{\theta}$ を生成するため、事後の構造（相関など）を活用しておらず、**非効率**になりがちです。**MCMC-ABC** は、MCMC の枠組みで $\boldsymbol{\theta}$ を探索し、受理判定に ABC の基準（距離 $\leq \varepsilon$）を用います。

### アルゴリズム（ABC-MCMC）

1. 現在の状態を $\boldsymbol{\theta}$ とする
2. 提案分布 $q(\boldsymbol{\theta}^* \mid \boldsymbol{\theta})$ から候補 $\boldsymbol{\theta}^*$ を生成
3. $\boldsymbol{\theta}^*$ に基づき $\mathbf{y}_{\text{sim}} \sim p(\cdot \mid \boldsymbol{\theta}^*)$ をシミュレート
4. $d(S(\mathbf{y}_{\text{obs}}), S(\mathbf{y}_{\text{sim}})) \leq \varepsilon$ であれば、MH と同様に受理確率
   $$\alpha = \min\left(1, \frac{p(\boldsymbol{\theta}^*) \, q(\boldsymbol{\theta} \mid \boldsymbol{\theta}^*)}{p(\boldsymbol{\theta}) \, q(\boldsymbol{\theta}^* \mid \boldsymbol{\theta})}\right)$$
   で受理。否則棄却
5. 受理なら $\boldsymbol{\theta}^*$、棄却なら $\boldsymbol{\theta}$ を次の状態とする
6. 1–5 を繰り返す

**ポイント**：尤度の比は使わず、** ABC の条件（距離 $\leq \varepsilon$）を満たした候補だけ**を MH の受理判定の対象にする。条件を満たした場合、事前と提案の比だけで受理確率が決まる（尤度が定数とみなせるため）。

### 定常分布

MCMC-ABC の定常分布は、真の事後 $p(\boldsymbol{\theta} \mid \mathbf{y}_{\text{obs}})$ ではなく、**ABC 事後** $p_\varepsilon(\boldsymbol{\theta} \mid S(\mathbf{y}_{\text{obs}}))$ に収束します。$\varepsilon \to 0$ の極限で、$S$ が十分統計量であれば真の事後に近づきます。

### 効率化

- **良好な提案**：事後の大まかな形に合わせた提案分布を使うと、受理率が上がる
- **閾値**：$\varepsilon$ を適切に選ぶ。小さすぎると受理率が極端に下がる
- **要約統計量**：情報量の多い $S$ を選ぶと、同じ $\varepsilon$ でも近似の質が上がる

### 限界と注意点

- **要約統計量**：$S$ が十分でないと、ABC 事後は真の事後からずれる
- **シミュレーションコスト**：各候補ごとにシミュレートが必要。モデルが重いと計算時間がかかる
- **閾値の選択**：$\varepsilon$ の選び方によって近似のトレードオフが変わる

### 実装

- **R**：`EasyABC`、`abc` など
- **Python**：`pyabc` など
- 自作する場合、既存の MCMC コードに「尤度の代わりに ABC 受理条件」を組み込む形で実装できる

---

## まとめ：13.4 のポイント

| 項目             | 内容                                                        |
| ---------------- | ----------------------------------------------------------- |
| 尤度が困難な場合 | シミュレーションと距離で尤度を代替。ABC の基本原理          |
| 基本アルゴリズム | Rejection ABC、要約統計量、閾値。逐次 ABC で効率化          |
| MCMC-ABC         | MCMC の枠組みで ABC を実行。提案・受理判定に ABC 条件を使用 |

第 14 章では、**応用事例**（統計モデリング、分野別応用）を扱います。
