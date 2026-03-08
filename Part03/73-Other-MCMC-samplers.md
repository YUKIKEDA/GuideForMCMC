# 7.3 その他の重要なサンプラー

本節では、**MALA**、**並列テンパリング**、**population-based MCMC**、**Riemann Manifold HMC** を学びます。いずれも実務や研究でよく使われる拡張であり、特定の状況で MH や HMC を補完します。

---

## 7.3.1 メトロポリス調整ランジュバンアルゴリズム（MALA）

### ランジュバン力学

**ランジュバン dynamics** は、確率微分方程式
$$d\boldsymbol{\theta} = \nabla \log \pi(\boldsymbol{\theta}) \, dt + \sqrt{2} \, d\mathbf{W}_t$$
で与えられます。$\mathbf{W}_t$ はブラウン運動です。この diffusion の不変分布は $\pi$ です。

離散化すると、
$$\boldsymbol{\theta}^* = \boldsymbol{\theta} + \varepsilon^2 \nabla \log \pi(\boldsymbol{\theta}) + \varepsilon \boldsymbol{\zeta}, \quad \boldsymbol{\zeta} \sim \mathcal{N}(0, \mathbf{I})$$

勾配方向にドリフトし、そこにランダムノイズを加える形です。RWM と異なり、**勾配**によって事後確率の高い方向へ進みます。

### 提案分布と受理確率

MALA では、上記の離散化を**提案分布**として使います。
$$q(\boldsymbol{\theta}^* \mid \boldsymbol{\theta}) = \mathcal{N}\left(\boldsymbol{\theta}^* \mid \boldsymbol{\theta} + \varepsilon^2 \nabla \log \pi(\boldsymbol{\theta}), 2\varepsilon^2 \mathbf{I}\right)$$

提案は**非対称**なので、MH の一般受理確率を用います。
$$\alpha = \min\left(1, \frac{\pi(\boldsymbol{\theta}^*) \, q(\boldsymbol{\theta} \mid \boldsymbol{\theta}^*)}{\pi(\boldsymbol{\theta}) \, q(\boldsymbol{\theta}^* \mid \boldsymbol{\theta})}\right)$$

### HMC との関係

- **HMC**：複数ステップのリープフロッグで trajectory を進め、メトロポリス補正
- **MALA**：ランジュバン dynamics の **1 ステップ**離散化を提案とする MH

MALA は HMC の「1 ステップ版」と解釈できます。勾配を活用する点では HMC に近いが、1 ステップのため trajectory は短く、複雑な事後では HMC より混合が遅くなることが多いです。

### 長所・短所

| 長所                                            | 短所                                              |
| ----------------------------------------------- | ------------------------------------------------- |
| 勾配を利用し、RWM より効率的                    | 1 ステップのため、HMC より混合が遅い場合がある    |
| 実装が HMC より単純                             | ステップサイズ $\varepsilon$ のチューニングが必要 |
| 受理率の最適値は約 0.574（Roberts & Rosenthal） | 勾配の計算が必須                                  |

---

## 7.3.2 並列テンパリング（Parallel Tempering）

### アイデア

事後分布が**多峰**や**複雑な形状**のとき、1 本のチェーンだけでは局所的なモードに縛られ、モード間の移動が困難になります。**テンパリング**では、**温度** $T \geq 1$ を導入し、
$$\pi_T(\boldsymbol{\theta}) \propto \pi(\boldsymbol{\theta})^{1/T}$$
を考えます。$T > 1$ のとき、分布は平らになり、探索がしやすくなります。

### 並列チェーン

複数の温度 $T_1 = 1 < T_2 < \cdots < T_K$ で $K$ 本のチェーンを並列に走らせます。

- $T_1 = 1$：目標分布 $\pi$
- $T_k > 1$：平滑化された分布。高温ほど探索しやすい

各チェーンは通常の MCMC（MH、HMC など）で更新します。

### 状態の交換（Swap）

隣接する温度のチェーン $i$ と $i+1$ の状態を、確率
$$\alpha_{\text{swap}} = \min\left(1, \frac{\pi_{T_{i+1}}(\boldsymbol{\theta}_i) \, \pi_{T_i}(\boldsymbol{\theta}_{i+1})}{\pi_{T_i}(\boldsymbol{\theta}_i) \, \pi_{T_{i+1}}(\boldsymbol{\theta}_{i+1})}\right)$$
で交換します。これにより、低温のチェーン（目標分布）が高温チェーンから良い候補を受け取り、モード間の移動が促されます。

### 温度の設定

- 温度は等比数列や経験則で選ぶことが多い
- 隣接温度間の swap 確率が 0.2–0.4 程度になるよう調整
- 温度が少なすぎると swap が起きにくく、多すぎると計算コストが増える

### 計算コスト

$K$ 本のチェーンを走らせるため、通常の $K$ 倍の計算量になります。低温チェーン（$T=1$）のサンプルのみを解析に使うことが多いです。

---

## 7.3.3 Population-based MCMC（DEMC, DE-MC 等）

### アイデア

**Population-based MCMC** では、複数のチェーン（population）を同時に走らせ、チェーン間の情報を使って提案を構成します。これにより、相関の強い事後や多峰分布への対処を目指します。

### 差 evolution（Differential Evolution）

**Differential Evolution** に基づく MCMC（DE-MC, ter Braak 2006）では、2 本以上のチェーンからランダムに選んだ状態の**差**をノイズとして加えます。

$$\boldsymbol{\theta}^* = \boldsymbol{\theta}_i + \gamma (\boldsymbol{\theta}_a - \boldsymbol{\theta}_b) + \boldsymbol{\varepsilon}$$

- $\boldsymbol{\theta}_i$：更新対象のチェーン
- $\boldsymbol{\theta}_a, \boldsymbol{\theta}_b$：他チェーンからランダムに選択（$a \neq b \neq i$）
- $\gamma$：スケール因子（例：2.38 / $\sqrt{2d}$）
- $\boldsymbol{\varepsilon}$：小さなランダム摂動（オプション）

### 利点

- 提案のスケール・方向が、population の広がりから**自動的に**決まる
- 事後の相関や細長さを population が学習し、それに沿った提案が可能
- 複数チェーンを並列実行するため、計算機の並列化とも相性が良い

### DEMC と DREAM

- **DEMC**：差 evolution を MH の提案に組み込む
- **DREAM**（Differential Evolution Adaptive Metropolis）：複数の差を組み合わせ、適応的にスケールを調整

### 適用場面

- 相関の強い高次元事後
- 多峰分布
- 事前の知識が少ない場合の探索

---

## 7.3.4 Riemann Manifold HMC（RMHMC）※発展

### 動機

通常の HMC では、質量行列 $\mathbf{M}$ は（適応しても）パラメータに依存しないか、せいぜい定数行列です。しかし事後分布の**曲率**はパラメータごとに異なります。谷が細い方向と広い方向で、最適なステップサイズや運動量のスケールは異なります。

**Riemann Manifold HMC**（Girolami & Calderhead, 2011）では、パラメータ空間を**リーマン多様体**とみなし、各点で**計量テンソル**（曲率に応じた「距離」）を定義します。質量行列をこの計量に一致させることで、曲率に適応した探索を実現します。

### 計量テンソル

計量として**フィッシャー情報行列**を用いることが多いです。
$$\mathbf{G}(\boldsymbol{\theta}) = E\left[ \nabla \log p(\mathbf{y} \mid \boldsymbol{\theta}) \, (\nabla \log p(\mathbf{y} \mid \boldsymbol{\theta}))^\top \right]$$

または、負のヘッセ行列 $-\nabla^2 \log \pi(\boldsymbol{\theta})$ の正定値部分を使う方法もあります。

質量行列を $\mathbf{M}(\boldsymbol{\theta}) = \mathbf{G}(\boldsymbol{\theta})$ とし、リープフロッグを**一般化**した数値積分を使います。このとき、運動方程式は計量に依存し、局所的な曲率を反映します。

### 実装の複雑さ

- 計量 $\mathbf{G}(\boldsymbol{\theta})$ の計算が必要（行列の評価、逆行列やコレスキー分解）
- 一般化されたリープフロッグは**暗黙的**になり、各ステップで非線形方程式を解く必要がある
- 高次元では $\mathbf{G}$ の計算コストが大きい

### 適用と限界

- 曲率が大きく変わるモデルで、通常の HMC より効率が良くなる場合がある
- 実装の複雑さと計算コストのため、標準的な HMC/NUTS より利用は限定的
- 研究レベルでの応用や、特定のモデルクラス向けの実装がある

---

## まとめ：7.3 のポイント

| 手法                      | 特徴                     | 主な適用場面                     |
| ------------------------- | ------------------------ | -------------------------------- |
| MALA                      | 勾配を使う 1 ステップ MH | RWM より効率的、HMC よりシンプル |
| 並列テンパリング          | 複数温度で swap          | 多峰分布、複雑な事後             |
| Population-based（DE-MC） | 複数チェーンの差で提案   | 相関・多峰、適応的なスケール     |
| RMHMC                     | 計量に基づく HMC         | 曲率が重要、発展トピック         |

第 8 章では、MCMC の**収束診断**を体系的に学びます。
