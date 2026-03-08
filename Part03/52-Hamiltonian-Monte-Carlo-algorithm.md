# 5.2 ハミルトニアン・モンテカルロのアルゴリズム

本節では、5.1 で学んだハミルトン力学を MCMC アルゴリズムに組み立てる手順を学びます。事後分布をポテンシャルエネルギーに対応させ、運動量を補助変数として導入し、リープフロッグ積分で軌道を近似した後、メトロポリス補正で数値誤差を補います。

---

## 5.2.1 事後分布とポテンシャルエネルギー

### 目標分布の表現

目標とする分布を $\pi(\boldsymbol{\theta})$（事後分布 $p(\boldsymbol{\theta} \mid \mathbf{y})$ に相当）とします。HMC では、**ポテンシャルエネルギー**を
$$U(\boldsymbol{\theta}) = -\log \pi(\boldsymbol{\theta})$$
で定義します。

正規化定数 $Z$ を使って $\pi(\boldsymbol{\theta}) = \tilde{\pi}(\boldsymbol{\theta}) / Z$ とおいても、
$$U(\boldsymbol{\theta}) = -\log \tilde{\pi}(\boldsymbol{\theta}) + \log Z$$
となり、$\log Z$ は $\boldsymbol{\theta}$ に依存しない定数なので、**勾配** $\nabla U$ の計算には影響しません。したがって、非正規化密度 $\tilde{\pi}$ だけで $U$ とその勾配が定まります。

### ポテンシャルと事後確率の関係

- $U$ が小さい（谷底）↔ $\pi$ が大きい（事後確率が高い）
- $U$ が大きい（山）↔ $\pi$ が小さい
- $\nabla U(\boldsymbol{\theta}) = -\nabla \log \pi(\boldsymbol{\theta})$ は、事後確率が最も急峻に増える方向の逆向き（最も急に減る方向）

### ベイズの場合

$\pi(\boldsymbol{\theta}) = p(\boldsymbol{\theta} \mid \mathbf{y}) \propto p(\mathbf{y} \mid \boldsymbol{\theta}) \, p(\boldsymbol{\theta})$ なので、
$$U(\boldsymbol{\theta}) = -\log p(\mathbf{y} \mid \boldsymbol{\theta}) - \log p(\boldsymbol{\theta})$$
となり、**対数尤度**と**対数事前**の和の符号を反転したものがポテンシャルです。

勾配は
$$\nabla U(\boldsymbol{\theta}) = -\nabla \log p(\mathbf{y} \mid \boldsymbol{\theta}) - \nabla \log p(\boldsymbol{\theta})$$
で、自動微分により効率的に計算できます（Stan などの実装では必須）。

---

## 5.2.2 運動量変数の導入

### 拡張された分布

位置（パラメータ）$\boldsymbol{\theta}$ に加え、**運動量** $\mathbf{p} \in \mathbb{R}^d$ を導入します。

**結合分布**を
$$p(\boldsymbol{\theta}, \mathbf{p}) \propto \exp(-H(\boldsymbol{\theta}, \mathbf{p})) = \exp(-U(\boldsymbol{\theta})) \, \exp(-K(\mathbf{p}))$$
と定義します。ここで
$$H(\boldsymbol{\theta}, \mathbf{p}) = U(\boldsymbol{\theta}) + K(\mathbf{p}) = -\log \pi(\boldsymbol{\theta}) + \frac{1}{2} \mathbf{p}^\top \mathbf{M}^{-1} \mathbf{p}$$

運動エネルギーは $K(\mathbf{p}) = \frac{1}{2} \mathbf{p}^\top \mathbf{M}^{-1} \mathbf{p}$ とします（$\mathbf{M}$ は質量行列）。

### 運動量の周辺分布

$H = U + K$ で $U$ と $K$ が独立な変数に依存するため、
$$p(\boldsymbol{\theta}, \mathbf{p}) \propto \pi(\boldsymbol{\theta}) \, \exp\left( -\frac{1}{2} \mathbf{p}^\top \mathbf{M}^{-1} \mathbf{p} \right)$$

したがって、
- $\boldsymbol{\theta}$ の周辺分布は $\pi(\boldsymbol{\theta})$（目標分布）
- $\mathbf{p}$ の周辺分布は $\mathcal{N}(0, \mathbf{M})$（独立）

### 運動量のサンプリング

各 HMC ステップの最初に、運動量を
$$\mathbf{p} \sim \mathcal{N}(0, \mathbf{M})$$
からサンプリングします。これにより、軌道の初期エネルギーがランダム化され、異なるエネルギーレベルで探索できるようになります。

### 質量行列 $\mathbf{M}$ の役割

$\mathbf{M}$ は運動量の共分散を決めます。
- $\mathbf{M} = \mathbf{I}$：各成分が独立で分散 1
- $\mathbf{M} = \widehat{\boldsymbol{\Sigma}}^{-1}$（事後共分散の逆）：パラメータのスケール・相関を考慮した「重さ」。事後が細長い方向では運動量の分散を小さくし、探索のスケールを合わせる

質量行列の選択は 5.3 節で詳述します。

---

## 5.2.3 リープフロッグ積分（Leapfrog Integrator）

### なぜ数値積分か

運動方程式
$$\frac{d\boldsymbol{\theta}}{dt} = \mathbf{M}^{-1} \mathbf{p}, \quad \frac{d\mathbf{p}}{dt} = -\nabla U(\boldsymbol{\theta})$$
は一般に解析的に解けません。数値積分で軌道を近似します。

### シンプレクティック性

**シンプレクティック積分**は、位相空間の体積を保存する数値解法です。通常のオイラー法などは体積を保存せず、長時間積分でエネルギーがドリフトします。シンプレクティック法では、このドリフトが抑えられ、HMC の受理率を高く保ちやすくなります。

### リープフロッグ法（Leapfrog / Verlet）

ステップサイズ $\varepsilon$、ステップ数 $L$ で、$(\boldsymbol{\theta}^{(0)}, \mathbf{p}^{(0)})$ から $(\boldsymbol{\theta}^{(L)}, \mathbf{p}^{(L)})$ を求める手順です。

**半ステップで運動量を更新、全ステップで位置を更新**する形がよく使われます。

1. **運動量の半ステップ**：
   $$\mathbf{p}^{(1/2)} = \mathbf{p}^{(0)} - \frac{\varepsilon}{2} \nabla U(\boldsymbol{\theta}^{(0)})$$

2. **位置・運動量の交互更新**（$i = 1, \ldots, L-1$）：
   $$\boldsymbol{\theta}^{(i)} = \boldsymbol{\theta}^{(i-1)} + \varepsilon \, \mathbf{M}^{-1} \mathbf{p}^{(i-1/2)}$$
   $$\mathbf{p}^{(i+1/2)} = \mathbf{p}^{(i-1/2)} - \varepsilon \, \nabla U(\boldsymbol{\theta}^{(i)})$$

3. **最後の位置更新**：
   $$\boldsymbol{\theta}^{(L)} = \boldsymbol{\theta}^{(L-1)} + \varepsilon \, \mathbf{M}^{-1} \mathbf{p}^{(L-1/2)}$$

4. **最後の運動量の半ステップ**（軌道の終点で対称にするため）：
   $$\mathbf{p}^{(L)} = \mathbf{p}^{(L-1/2)} - \frac{\varepsilon}{2} \nabla U(\boldsymbol{\theta}^{(L)})$$

### 可逆性

リープフロッグは**可逆**です。$\varepsilon$ を $-\varepsilon$ に替えて同じ回数ステップを進めると、元の状態に戻ります。これが detailed balance を満たす MCMC を構成するために重要です。

### 1 ステップあたりの勾配評価

1 回のリープフロッグステップで $\nabla U$ を 1 回評価します。$L$ ステップで $L$ 回の勾配評価です。

---

## 5.2.4 メトロポリス補正

### 数値積分の誤差

リープフロッグはシンプレクティックですが、**完全にはエネルギーを保存しません**。離散化誤差により $H(\boldsymbol{\theta}^{(L)}, \mathbf{p}^{(L)}) \neq H(\boldsymbol{\theta}^{(0)}, \mathbf{p}^{(0)})$ となることがあります。このまま受理すると、目標分布からのサンプルではなくなってしまいます。

### メトロポリス受理ステップ

リープフロッグで得た $(\boldsymbol{\theta}^*, \mathbf{p}^*) = (\boldsymbol{\theta}^{(L)}, \mathbf{p}^{(L)})$ を**受理確率**
$$\alpha = \min\left(1, \exp\left( -H(\boldsymbol{\theta}^*, \mathbf{p}^*) + H(\boldsymbol{\theta}, \mathbf{p}) \right) \right) = \min\left(1, \exp(\Delta H)\right)$$
で受理するか判定します。ここで $\Delta H = H(\boldsymbol{\theta}, \mathbf{p}) - H(\boldsymbol{\theta}^*, \mathbf{p}^*)$ はエネルギー差です。

- 受理：$\boldsymbol{\theta}^*$ を次のサンプルとする（運動量は捨てる）
- リジェクト：現在の $\boldsymbol{\theta}$ を繰り返す

### 受理確率がこの形になる理由

- リープフロッグは**体積保存**（シンプレクティック）なので、提案のヤコビアンは 1
- 結合分布 $p(\boldsymbol{\theta}, \mathbf{p}) \propto \exp(-H)$ に対する詳細釣り合いから、受理確率が $\min(1, \exp(-\Delta H))$ となる

$\Delta H$ が負（エネルギーが増加）だと受理確率が 1 未満となり、リジェクトの可能性があります。

### 実装上の注意

- **対数空間**：$\log \alpha = \min(0, -\Delta H)$。$\Delta H$ が大きいとオーバーフローするので、直接 $\min(0, -\Delta H)$ を使う
- **運動量は捨てる**：受理後、次のステップで新しい $\mathbf{p} \sim \mathcal{N}(0, \mathbf{M})$ をサンプリングする。これにより、マルコフ性が保たれる
- **リジェクト時**：現在の $(\boldsymbol{\theta}, \mathbf{p})$ をそのまま次のステップの初期値にする。運動量も捨てずに使うか、新しい運動量をサンプリングするかは実装による（新しい運動量をサンプリングする方式が一般的）

---

## HMC アルゴリズムの擬似コード

```
入力：対数事後（または非正規化対数密度）log π(θ)、その勾配 ∇log π、質量行列 M、
      ステップサイズ ε、ステップ数 L、初期値 θ^(0)、反復数 T

for t = 0, 1, ..., T-1:
    1. 運動量をサンプリング：p ~ N(0, M)
    2. (θ*, p*) = Leapfrog(θ^(t), p, ε, L)
    3. ΔH = H(θ*, p*) - H(θ^(t), p)
    4. u ~ Uniform(0, 1)
    5. if log(u) ≤ -ΔH:
           θ^(t+1) = θ*
       else:
           θ^(t+1) = θ^(t)
```

---

## まとめ：5.2 のポイント

| 要素             | 内容                                                                                                                                                 |
| ---------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
| ポテンシャル     | $U(\boldsymbol{\theta}) = -\log \pi(\boldsymbol{\theta})$。勾配は $\nabla U = -\nabla \log \pi$                                                      |
| 運動量           | $\mathbf{p} \sim \mathcal{N}(0, \mathbf{M})$。結合分布 $p(\boldsymbol{\theta}, \mathbf{p}) \propto \exp(-H)$ の周辺で $\boldsymbol{\theta} \sim \pi$ |
| リープフロッグ   | シンプレクティック・可逆。半ステップで運動量、全ステップで位置を更新                                                                                 |
| メトロポリス補正 | $\alpha = \min(1, \exp(-\Delta H))$。数値誤差を補正                                                                                                  |

5.3 節では、ステップサイズ $\varepsilon$ とステップ数 $L$ のチューニング、質量行列の選択、HMC の長所と短所を学びます。
