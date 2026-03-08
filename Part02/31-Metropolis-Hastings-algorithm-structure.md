# 3.1 メトロポリス・ヘイスティングス法のアルゴリズム構造

本節では、MCMC の代表的なアルゴリズムである**メトロポリス・ヘイスティングス法**（Metropolis–Hastings algorithm, MH 法）の構造を学びます。提案分布の役割、受理確率の導出、そして具体的な実装手順までを扱います。第 2 章で学んだ詳細釣り合い条件が、ここでアルゴリズムとして具体化されます。

---

## 3.1.1 提案分布（Proposal Distribution）の役割

### 基本アイデア

目標とする分布 $\pi(\theta)$（事後分布 $p(\theta \mid \mathbf{y})$ に相当）から直接サンプリングできないとき、**サンプリング可能な提案分布** $q(\theta^* \mid \theta)$ から候補を生成し、**受理・リジェクト**で補正して、目標分布を定常分布とするマルコフ連鎖を構築します。

### 提案分布 $q(\theta^* \mid \theta)$

- **意味**：現在の状態 $\theta$ が与えられたとき、次の候補 $\theta^*$ を生成するための条件付き分布
- **要求**：$q$ からサンプリング可能で、$q(\theta^* \mid \theta)$ の値が計算できること
- **任意性**：$q$ の形は比較的自由。ランダムウォーク型、独立型など（3.2 節で詳述）

### 受理確率 $\alpha(\theta \to \theta^*)$

候補 $\theta^*$ を**受理**する確率を $\alpha(\theta \to \theta^*)$ とします。受理されれば $X_{t+1} = \theta^*$、リジェクトされれば $X_{t+1} = \theta$（その場に留まる）です。

### 推移の構造

1. 現在の状態 $\theta^{(t)} = \theta$
2. 候補を生成：$\theta^* \sim q(\cdot \mid \theta)$
3. 受理確率 $\alpha(\theta \to \theta^*)$ で受理するか判定
4. 受理なら $\theta^{(t+1)} = \theta^*$、リジェクトなら $\theta^{(t+1)} = \theta$

この 1–4 を繰り返すと、適切な $\alpha$ を選べば $\pi$ が定常分布となります。その $\alpha$ を 3.1.2 で導出します。

### 提案分布の選択が効率に与える影響

- 提案が**狭い**：小さなステップばかりで、探索が遅い（自己相関が高い）
- 提案が**広すぎる**：候補が事後確率の低い領域に飛び、受理率が低下し、やはり探索が遅い
- **適度なスケール**：受理率とステップサイズのバランスが重要（3.3 節で詳述）

---

## 3.1.2 受理確率の導出

### 目標

詳細釣り合いを満たす受理確率 $\alpha(\theta \to \theta^*)$ を求める。これにより、$\pi$ が定常分布となる。

### 推移密度

現在 $\theta$、候補 $\theta^*$ のとき、実際に $\theta^*$ へ遷移する確率（密度）は
$$p(\theta \to \theta^*) = q(\theta^* \mid \theta) \, \alpha(\theta \to \theta^*)$$

リジェクトして $\theta$ に留まる確率は
$$r(\theta) = 1 - \int q(\theta^* \mid \theta) \, \alpha(\theta \to \theta^*) \, d\theta^*$$

### 詳細釣り合い条件

$\pi$ を定常分布とするには、任意の $\theta, \theta^*$ に対して
$$\pi(\theta) \, q(\theta^* \mid \theta) \, \alpha(\theta \to \theta^*) = \pi(\theta^*) \, q(\theta \mid \theta^*) \, \alpha(\theta^* \to \theta)$$
が成り立てばよい。

### 標準的な選択

$\alpha(\theta \to \theta^*)$ と $\alpha(\theta^* \to \theta)$ の少なくとも一方は 1 以下である必要がある。通常、
$$\alpha(\theta \to \theta^*) = \min\left(1, \frac{\pi(\theta^*) \, q(\theta \mid \theta^*)}{\pi(\theta) \, q(\theta^* \mid \theta)}\right)$$
とし、$\alpha(\theta^* \to \theta)$ は詳細釣り合いから自動的に決まるようにする。

### 導出の流れ

詳細釣り合いより
$$\frac{\alpha(\theta \to \theta^*)}{\alpha(\theta^* \to \theta)} = \frac{\pi(\theta^*) \, q(\theta \mid \theta^*)}{\pi(\theta) \, q(\theta^* \mid \theta)} =: r$$

$r \geq 1$ のとき：$\alpha(\theta \to \theta^*) = 1$、$\alpha(\theta^* \to \theta) = 1/r$ とすると釣り合う。
$r < 1$ のとき：$\alpha(\theta \to \theta^*) = r$、$\alpha(\theta^* \to \theta) = 1$ とすると釣り合う。

いずれも
$$\alpha(\theta \to \theta^*) = \min(1, r) = \min\left(1, \frac{\pi(\theta^*) \, q(\theta \mid \theta^*)}{\pi(\theta) \, q(\theta^* \mid \theta)}\right)$$
となる。

### 正規化定数は不要

$\pi(\theta) = \tilde{\pi}(\theta) / Z$ とおくと、
$$\frac{\pi(\theta^*)}{\pi(\theta)} = \frac{\tilde{\pi}(\theta^*)}{\tilde{\pi}(\theta)}$$
となり、$Z$ は約分される。したがって、**非正規化密度** $\tilde{\pi}(\theta) \propto p(\mathbf{y} \mid \theta) p(\theta)$ だけで受理確率が計算できます。これが MCMC の大きな利点です。

### Metropolis の特殊ケース（対称な提案）

$q(\theta^* \mid \theta) = q(\theta \mid \theta^*)$ のとき（対称な提案、例：$\theta^* = \theta + \varepsilon$、$\varepsilon \sim \mathcal{N}(0, \sigma^2)$）、
$$\alpha(\theta \to \theta^*) = \min\left(1, \frac{\pi(\theta^*)}{\pi(\theta)}\right)$$
となる。これがオリジナルの **Metropolis 法**（1953）の受理確率です。

---

## 3.1.3 アルゴリズムの擬似コードと実装手順

### 擬似コード

```
入力：目標密度 π(θ)（または非正規化密度 π̃(θ)）、提案分布 q(θ*|θ)、初期値 θ^(0)、反復数 T

for t = 0, 1, ..., T-1:
    1. 候補を生成：θ* ~ q(· | θ^(t))
    2. 受理確率を計算：
       α = min(1, π(θ*) q(θ^(t)|θ*) / (π(θ^(t)) q(θ*|θ^(t))))
       　※ π は非正規化密度でよい
    3. u ~ Uniform(0, 1) を生成
    4. if u ≤ α:
           θ^(t+1) = θ*
       else:
           θ^(t+1) = θ^(t)
```

### 実装上の注意点

| 項目                 | 注意                                                                                                                                                  |
| -------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------- |
| **数値安定性**       | $\pi$ や $q$ が非常に小さいとオーバーフロー・アンダーフローが起きる。**対数**で計算し、$\log \alpha$ を求めてから $\alpha = \exp(\log \alpha)$ とする |
| **対数での受理判定** | $u \leq \alpha \Leftrightarrow \log u \leq \log \alpha$。$\log u$ は $\text{Exponential}(1)$ の符号を反転した分布からサンプリング可能                 |
| **初期値**           | 事後確率が十分に正の領域から選ぶ。悪い初期値だと burn-in が長くなる                                                                                   |
| **Burn-in**          | 最初の $B$ サンプルは捨て、$t = B, B+1, \ldots, T$ を解析に使う                                                                                       |

### 対数空間での受理確率計算

$\log r = \log \pi(\theta^*) + \log q(\theta \mid \theta^*) - \log \pi(\theta) - \log q(\theta^* \mid \theta)$ を計算し、
$$\alpha = \min(1, \exp(\log r))$$
とする。$\log r > 0$ のとき $\alpha = 1$、$\log r \leq 0$ のとき $\alpha = \exp(\log r)$。

受理判定：$\log u \leq \log \alpha \Leftrightarrow \log u \leq \min(0, \log r)$。$\log u \sim -\text{Exp}(1)$ なので、$-\log u \sim \text{Exp}(1)$ を生成し、
$$-\log u \geq -\min(0, \log r) = \max(0, -\log r)$$
つまり $\log u \leq \log \alpha$ をチェックする。実装上は、
$$\log u \leq \log \alpha \iff \log u \leq \log r \quad (\text{since } \log \alpha = \min(0, \log r))$$
となるので、`log(r) >= log(u)` または `log(r) >= log(rand())` で受理を判定できる（$u \sim \text{Uniform}(0,1)$ のとき $\log u$ は負なので、$r \geq 1$ なら常に受理）。

### Python 風の実装例（1 変量）

```python
import numpy as np

def metropolis_hastings(log_pi, q_sample, q_logpdf, theta_init, n_iter):
    """
    log_pi: 目標分布の対数密度（非正規化でよい）
    q_sample: 提案分布からのサンプリング関数 q_sample(theta) -> theta_new
    q_logpdf: 提案分布の対数密度 q_logpdf(theta_new, theta_old)
    """
    theta = theta_init
    samples = []
    for _ in range(n_iter):
        theta_star = q_sample(theta)
        log_r = (log_pi(theta_star) + q_logpdf(theta, theta_star) 
                 - log_pi(theta) - q_logpdf(theta_star, theta))
        if np.log(np.random.rand()) <= min(0, log_r):
            theta = theta_star  # 受理
        # リジェクトの場合は theta をそのまま
        samples.append(theta)
    return np.array(samples)
```

### 出力の解釈

- $\{\theta^{(B)}, \theta^{(B+1)}, \ldots, \theta^{(T)}\}$ は、定常分布 $\pi$ に収束したマルコフ連鎖のサンプルとみなせる（$B$ は burn-in）
- サンプル平均 $\frac{1}{T-B} \sum_{t=B}^{T} h(\theta^{(t)})$ で $E_\pi[h(\theta)]$ を推定
- サンプルは**相関**しているため、有効サンプルサイズ（ESS）は $T-B$ より小さくなる

---

## まとめ：3.1 のポイント

| 要素           | 内容                                                                                                                    |
| -------------- | ----------------------------------------------------------------------------------------------------------------------- |
| **提案分布**   | 候補を生成する $q(\theta^* \mid \theta)$。サンプリングと密度評価が可能であること                                        |
| **受理確率**   | $\alpha = \min(1, \frac{\pi(\theta^*) q(\theta\mid\theta^*)}{\pi(\theta) q(\theta^*\mid\theta)})$。詳細釣り合いから導出 |
| **正規化不要** | $\pi$ は非正規化密度でよい                                                                                              |
| **実装**       | 対数計算で数値安定性を確保。 burn-in を捨ててから解析                                                                   |

3.2 節では、提案分布の主な変種（ランダムウォーク、独立、適応型）を、3.3 節では実践的なチューニングとよくある問題を学びます。
